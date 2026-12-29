"""Helpdesk agent — LangGraph StateGraph (TribalPilot-style).

    route ──► search_faqs ──┐
      │                     │
      ├─────► list_orgs ────┤
      │                     ▼
      └─────► escalate   generate ──► guard ──┬── retry(1x) ──► generate
                                            ├── translate ──► END  (am)
                                            └── END                  (en)

Honesty rule: the agent answers only from tool results; related-but-
insufficient context escalates instead of inventing policy. All
generation happens in English — Amharic replies come from a dedicated
translate node (the small AM model translates reliably but degenerates
on free generation).
"""
from __future__ import annotations

import logging
import re
from typing import TypedDict

from .. import config, store as _store
from . import llm, prompts
from .detect import detect_lang
from .knowledge import FaqStore

log = logging.getLogger(__name__)

_SYSTEM = prompts.SYSTEM
_TRANSLATE_SYS = prompts.TRANSLATE

# routing is lexical — see _ORG_Q/_HUMAN_Q (embeddings can't separate
# 'list orgs' from 'what services'; both live in the same neighborhood)

ESCALATE = prompts.ESCALATE

_ESCALATE_RE = re.compile(
    r"አላውቅም|don't know|do not know|escalat|ሰው ወኪል"
    r"|matching question|no matching|don't see|do not see"
    r"|don'?t have (any )?(information|info|data|details|record)"
    r"|no information|not able to|unable to|not sure", re.I)


def _degenerate(text: str) -> bool:
    """Small models collapse in two ways: low lexical variety overall,
    or a phrase repeated verbatim (አማረኛ እና እንግሊዝኛ… loops)."""
    toks = text.split()
    if len(toks) < 8:
        return False
    if len(set(toks)) / len(toks) < 0.45:
        return True
    tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    return any(tri.count(t) >= 2 for t in set(tri))


def _mostly_ethiopic(text: str) -> bool:
    """Generation is forced to English — an Ethiopic reply means the
    model disobeyed, and free Amharic generation is exactly the failure
    mode being guarded."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    return sum("ሀ" <= c <= "፿" for c in alpha) / len(alpha) > 0.4


def _grounded(reply: str, hits: list) -> bool:
    """Retrieval can surface a *related* FAQ that lacks the fact asked.
    Require the reply to share >=2 content words with the context —
    an invented answer drifts onto vocabulary the facts never used.
    Both sides romanized so Amharic↔English compare in one script."""
    from .knowledge import _romanize
    fact_toks = set()
    for f in hits:
        for side in (f.a_en, f.a_am):
            fact_toks |= {t for t in re.findall(r"[a-zA-Z]{4,}",
                          _romanize(side.lower()))}
    reply_toks = {t for t in re.findall(r"[a-zA-Z]{4,}",
                  _romanize(reply.lower()))}
    return len(reply_toks & fact_toks) >= 2


def _to_amharic(en_text: str) -> str:
    """EN reply → Amharic via the AM model's translation path."""
    try:
        out = llm.chat([
            {"role": "system", "content": _TRANSLATE_SYS},
            {"role": "user", "content": en_text}],
            model=config.MODEL or config.MODEL_AM,
            max_tokens=600).strip()
    except Exception:
        return ""
    return "" if _degenerate(out) else out


# ── graph ────────────────────────────────────────────────────────────

class S(TypedDict, total=False):
    question: str
    history: list
    lang: str
    action: str          # route's tool choice
    hits: list           # retrieved Faq objects
    context: str         # tool output fed to generate
    reply: str
    escalated: bool
    tool: str            # which tool actually ran (for reporting)
    orgs: list           # org slugs — list_orgs carries them verbatim


_ORG_Q = re.compile(
    r"list\b.{0,15}(orgs?|organizations?|companies|names)"
    r"|which\b.{0,15}(orgs?|organizations?|companies|businesses)"
    r"|what\b.{0,25}(orgs?|organizations?|companies|businesses)"
    r"|(orgs?|organizations?|companies)\b.{0,10}(are|do you|on|here|registered|available|supported)"
    r"|ድርጅቶች|ድርጅት", re.I)
_HUMAN_Q = re.compile(
    r"(talk|speak|connect|chat).*(human|agent|person|someone|real|staff)"
    r"|ሰው\s*ጋር|ወኪል|ሰራተኛ|አገልጋይ", re.I)


def _route_node(state: S, store: FaqStore) -> dict:
    """Lexical routing — meta-intents are a tiny fixed set where words
    beat vectors (embeddings can't separate 'list orgs' from 'what
    services' — both live in the same semantic neighborhood).
    Everything else defaults to the org's knowledge base."""
    q = state["question"]
    t = ("list_orgs" if _ORG_Q.search(q)
         else "escalate" if _HUMAN_Q.search(q)
         else "search_faqs")
    return {"action": t, "tool": t}


def _search_node(state: S, store: FaqStore) -> dict:
    hits = store.search(state["question"])
    ctx = "\n\n".join(f"Q: {f.q_en or f.q_am}\nA: {f.a_en or f.a_am}"
                      for f in hits)
    return {"hits": hits,
            "context": ctx or "No matching FAQ entries were found."}


def _orgs_node(state: S, store: FaqStore) -> dict:
    names = [s for s in _store.orgs() if s != "default"]
    # deterministic data — the LLM would only mangle or decline it;
    # the tool emits the reply directly and the graph skips generate
    reply = ("Organizations on this platform: " + ", ".join(names)
             if names else "No organizations are registered yet.")
    return {"hits": [], "reply": reply, "context": reply, "orgs": names}


def _generate_node(state: S, store: FaqStore) -> dict:
    messages = [{"role": "system", "content":
                 _SYSTEM + f"\n\nContext:\n{state['context']}"}]
    messages += (state.get("history") or [])[-8:]
    messages.append({"role": "user", "content": state["question"]})
    try:
        reply = llm.chat(messages, model=config.MODEL
                         or config.MODEL_EN).strip()
    except Exception:
        log.exception("generate failed")
        reply = ""
    return {"reply": reply}


def _guard_node(state: S, store: FaqStore) -> dict:
    """Quality gate: degenerate / disobedient-language / ungrounded
    replies retry once with the single best fact, then escalate."""
    reply = state["reply"]
    hits = state.get("hits") or []
    faq_q = state["action"] == "search_faqs"

    def bad(r: str) -> bool:
        if not r or _ESCALATE_RE.search(r) or _degenerate(r) \
                or _mostly_ethiopic(r):
            return True
        return faq_q and hits and not _grounded(r, hits)

    if not bad(reply):
        return {}
    if hits:
        # retry once — single fact can't echo meta-commentary
        f = hits[0]
        try:
            reply = llm.chat([
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content":
                 f"Question: {state['question']}\n\n"
                 f"Fact: {f.a_en or f.a_am}\n\n"
                 f"Answer the question using only the fact. "
                 f"Answer in English."}],
                model=config.MODEL or config.MODEL_EN).strip()
        except Exception:
            reply = ""
        if not bad(reply):
            return {"reply": reply}
    return {"reply": "", "escalated": True}


def _translate_node(state: S, store: FaqStore) -> dict:
    if state.get("action") == "list_orgs":
        # slugs are identifiers — emit a canned Amharic reply rather
        # than trusting the small model to transliterate them
        names = state.get("orgs") or []
        reply = ("በዚህ መድረክ ላይ የተመዘገቡ ድርጅቶች፦ " + ", ".join(names)
                 if names else "እስካሁን የተመዘገበ ድርጅት የለም።")
        return {"reply": reply}
    reply = _to_amharic(state["reply"])
    hits = state.get("hits") or []
    if not reply:
        # translation failed — the stored Amharic answer is still safe
        reply = hits[0].a_am if hits and hits[0].a_am else state["reply"]
    if _degenerate(reply):
        reply = hits[0].a_am if hits and hits[0].a_am else ESCALATE["am"]
        return {"reply": reply, "escalated": not hits}
    return {"reply": reply}


def _escalate_node(state: S, store: FaqStore) -> dict:
    return {"reply": ESCALATE[state.get("lang", "en")],
            "escalated": True}


def _build_graph(store: FaqStore):
    from langgraph.graph import END, StateGraph
    g = StateGraph(S)
    for name, fn in (("route", _route_node), ("search_faqs", _search_node),
                     ("list_orgs", _orgs_node), ("generate", _generate_node),
                     ("guard", _guard_node), ("translate", _translate_node),
                     ("escalate", _escalate_node)):
        g.add_node(name, lambda s, _f=fn: _f(s, store))
    g.set_entry_point("route")
    g.add_conditional_edges("route", lambda s: s["action"],
                          {"search_faqs": "search_faqs",
                           "list_orgs": "list_orgs",
                           "escalate": "escalate"})
    g.add_edge("search_faqs", "generate")
    g.add_edge("list_orgs", "guard")      # deterministic — no LLM needed
    g.add_edge("generate", "guard")
    g.add_conditional_edges(
        "guard",
        lambda s: ("escalate" if s.get("escalated")
                   else "translate" if s.get("lang") == "am" else "end"),
        {"escalate": "escalate", "translate": "translate", "end": END})
    g.add_edge("translate", END)
    g.add_edge("escalate", END)
    return g.compile()


def _classic(user_msg: str, store: FaqStore, history: list | None,
             lang: str) -> dict:
    """Fallback when langgraph can't run — retrieve once, answer once.
    Same honesty rules, none of the graph's retry/translate stages."""
    hits = store.search(user_msg)
    ctx = "\n\n".join(f"Q: {f.q_en or f.q_am}\nA: {f.a_en or f.a_am}"
                      for f in hits)
    messages = [{"role": "system", "content":
                 _SYSTEM + (f"\n\nContext:\n{ctx}" if ctx else
                            "\n\nNo matching FAQ entries were found.")}]
    messages += (history or [])[-8:]
    messages.append({"role": "user", "content": user_msg})
    try:
        reply = llm.chat(messages,
                         model=config.MODEL or config.MODEL_EN).strip()
    except Exception:
        reply = ""
    escalated = (not hits or not reply
                 or bool(_ESCALATE_RE.search(reply)))
    if lang == "am":
        reply = ESCALATE["am"] if escalated else \
            (_to_amharic(reply) or
             (hits[0].a_am if hits and hits[0].a_am else reply))
    elif not reply:
        reply = ESCALATE["en"]
    return {"answer": reply, "lang": lang, "escalated": escalated,
            "model": config.MODEL or config.MODEL_EN,
            "sources": [f.id for f in hits]}


def answer(user_msg: str, store: FaqStore,
           history: list | None = None) -> dict:
    lang = detect_lang(user_msg)
    try:
        out = _build_graph(store).invoke(
            {"question": user_msg, "history": history or [],
             "lang": lang, "escalated": False})
        reply = out.get("reply") or ESCALATE[lang]
        return {"answer": reply, "lang": lang,
                "escalated": bool(out.get("escalated")),
                "model": config.MODEL or config.MODEL_EN,
                "tool": out.get("tool", ""),
                "sources": [f.id for f in out.get("hits") or []]}
    except Exception:
        log.exception("graph failed — classic pipeline")
        return _classic(user_msg, store, history, lang)
