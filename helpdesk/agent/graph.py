"""Helpdesk agent — LangGraph StateGraph (TribalPilot-style).

    route ──► search_knowledge ──► generate ──► guard ──┬── retry ──► guard
      │                                           ├── translate ──► END
      ├─────► list_orgs ──┐                       ├── escalate ───► END
      ├─────► find_orgs ──┼──► guard ──┘          └── END
      ├─────► org_details ┘
      └─────► escalate ──► END

Directory intents (list/find/details) are deterministic — they emit
replies directly in both languages (reply + reply_am); the translate
node only handles LLM-generated English. `focus` is the drill-down
org: once a user lands on one org, subsequent questions search
that org's knowledge until they name a different one.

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
from .knowledge import KnowledgeStore, get_store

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
    """Retrieval can surface a *related* fact that lacks the fact asked.
    Require the reply to share >=2 content words with the context —
    an invented answer drifts onto vocabulary the facts never used.
    Both sides romanized so Amharic↔English compare in one script."""
    from .knowledge import _romanize
    fact_toks = set()
    for f in hits:
        for side in (f.text_en, f.text_am):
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
    hits: list           # retrieved Fact objects
    context: str         # tool output fed to generate
    reply: str
    reply_am: str        # deterministic nodes emit Amharic directly
    escalated: bool
    tool: str            # which tool actually ran (for reporting)
    focus: str           # drill-down org slug (session-pinned or named)


_ORG_Q = re.compile(
    # plural-only for what/which — 'what does this org do' is about
    # the FOCUSED org, not a directory listing
    r"list\b.{0,15}(orgs?|organizations?|companies|names)"
    r"|which\b.{0,15}(orgs|organizations?|companies|businesses)"
    r"|what\b.{0,25}(orgs|organizations?|companies|businesses)"
    r"|(orgs?|organizations?|companies)\b.{0,10}(are|do you|\bon\b|here|registered|available|supported)"
    r"|ድርጅቶች|ድርጅት", re.I)
_HUMAN_Q = re.compile(
    r"(talk|speak|connect|chat).*(human|agent|person|someone|real|staff)"
    r"|ሰው\s*ጋር|ወኪል|ሰራተኛ|አገልጋይ", re.I)


_DETAIL_Q = re.compile(
    r"phone|contact|number|call\b|reach|email|address|located|location|"
    r"where is|hours|open|schedule|ስልክ|አድራሻ|ቦታ|ሰዓት|ይገኛል|ያግኙ", re.I)
_FIND_Q = re.compile(
    r"\b(near|nearby|around|close to|looking for|find|any|need an?|"
    r"is there|are there|show me|search)\b"
    r"|አካባቢ|አቅራቢያ|አለ\b|አሉ\b|አለኝ|እፈልጋለሁ", re.I)


def _route_node(state: S, store: KnowledgeStore) -> dict:
    """Lexical routing — meta-intents are a tiny fixed set where words
    beat vectors (embeddings can't separate 'list orgs' from 'what
    services' — both live in the same semantic neighborhood).

    `focus` is the drill-down org: a named org wins, otherwise the
    session pin carries over. Naming an org without a detail keyword
    still searches THAT org's knowledge — the yellow-pages flow."""
    q = state["question"]
    named = _store.match_org(q)
    focus = (named or {}).get("slug") or state.get("focus") or ""
    if _HUMAN_Q.search(q):
        t = "escalate"
    elif _ORG_Q.search(q):
        t = "list_orgs"
    elif _DETAIL_Q.search(q) and (named or focus):
        t = "org_details"             # "phone of X" / focused "ስልክ አላችሁ?"
    elif named:
        t = "search_knowledge"             # asking ABOUT the org → its knowledge
    elif _FIND_Q.search(q) and not focus:
        t = "find_orgs"               # "hospital near bole" — not
        # when focused: "any discounts?" stays on the pinned org
    else:
        t = "search_knowledge"
    return {"action": t, "tool": t, "focus": focus}


def _ctx(hits: list) -> str:
    """Retrieved knowledge for the prompt — every row is a bare fact
    (service, price, discount bullet), never a Q&A scaffold."""
    return "\n".join(f"• {f.text_en or f.text_am}" for f in hits)


def _search_node(state: S, store: KnowledgeStore) -> dict:
    # drill-down: focused questions search the pinned org's knowledge
    s = get_store(state["focus"]) if state.get("focus") else store
    hits = s.search(state["question"])
    ctx = _ctx(hits)
    return {"hits": hits,
            "context": ctx or "No matching facts were found."}


def _org_card(r: dict) -> str:
    """One directory hit: name (kind) — area, then contact + the fact
    that matched, if the search was knowledge-driven."""
    s = "• " + (r["name"] or r["slug"])
    if r.get("category"):
        s += f" ({r['category']})"
    if r.get("area"):
        s += f" — {r['area']}"
    contact = "  ·  ".join(x for x in
                          (f"☎ {r['phone']}" if r.get("phone") else "",
                           r.get("url", "")) if x)
    if contact:
        s += "\n    " + contact
    if r.get("snippet"):
        s += f"\n    \"{r['snippet']}\""
    return s


def _orgs_node(state: S, store: KnowledgeStore) -> dict:
    rows = [r for r in _store.org_rows() if r["slug"] != "default"]
    # deterministic data — the LLM would only mangle or decline it;
    # emit both languages directly, slugs/names verbatim
    lst = "\n".join(_org_card(r) for r in rows)
    en = ("Organizations on this platform:\n" + lst
          if rows else "No organizations are registered yet.")
    am = ("በዚህ መድረክ ላይ የተመዘገቡ ድርጅቶች፦\n" + lst
          if rows else "እስካሁን የተመዘገበ ድርጅት የለም።")
    return {"hits": [], "reply": en, "reply_am": am, "context": en}


def _find_node(state: S, store: KnowledgeStore) -> dict:
    """'Hotels with a discount near Bole' — cross-org semantic search
    over profiles AND their knowledge, returning org cards with
    contact + the fact that matched."""
    rows = _store.search_directory(state["question"])
    if not rows:
        return {"reply": "", "escalated": True}
    lst = "\n".join(_org_card(r) for r in rows)
    single = len(rows) == 1
    en = ("I found this:\n" + lst + "\nAsk me for their contact "
          "details, or keep asking about them."
          if single else
          "Here's what I found:\n" + lst +
          "\nSay a name for contact details or to chat with them.")
    am = ("ይህን አገኘሁ፦\n" + lst + "\nስልክ ቁጥራቸውን ወይም ሌላ ጥያቄ ይጠይቁ።"
          if single else
          "እነዚህን አገኘሁ፦\n" + lst +
          "\nዝርዝር ለማግኘት ወይም ከእነርሱ ጋር ለመነጋገር ስሙን ይንገሩኝ።")
    return {"hits": [], "reply": en, "reply_am": am,
            "focus": rows[0]["slug"] if single else state.get("focus", "")}


def _detail_node(state: S, store: KnowledgeStore) -> dict:
    """Profile card for the focused/named org — the phone-number and
    location questions a directory exists to answer."""
    o = _store.org_profile(state["focus"]) if state.get("focus") else None
    if not o:
        return {"reply": "", "escalated": True}
    labels = {"phone": ("Phone", "ስልክ"), "address": ("Address", "አድራሻ"),
              "area": ("Area", "አካባቢ"), "hours": ("Hours", "የስራ ሰዓት"),
              "url": ("Web", "ድረገጽ")}
    en_bits, am_bits = [], []
    for k, (en_l, am_l) in labels.items():
        if o.get(k):
            en_bits.append(f"{en_l}: {o[k]}")
            am_bits.append(f"{am_l}: {o[k]}")
    name = o["name"] or o["slug"]
    cat = f" — {o['category']}" if o.get("category") else ""
    en = f"{name}{cat}." + (" " + " · ".join(en_bits) + "."
                            if en_bits else
                            " No contact details recorded yet.")
    am = f"{name}{cat}።" + (" " + " · ".join(am_bits) + "።"
                            if am_bits else
                            " የመገኛ መረጃ አልተመዘገበም።")
    return {"hits": [], "reply": en, "reply_am": am}


def _generate_node(state: S, store: KnowledgeStore) -> dict:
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


def _guard_node(state: S, store: KnowledgeStore) -> dict:
    """Quality gate: degenerate / disobedient-language / ungrounded
    replies retry once with the single best fact, then escalate."""
    reply = state["reply"]
    hits = state.get("hits") or []
    knowledge_q = state["action"] == "search_knowledge"

    def bad(r: str) -> bool:
        if not r or _ESCALATE_RE.search(r) or _degenerate(r) \
                or _mostly_ethiopic(r):
            return True
        if knowledge_q:
            if not hits:
                return True      # nothing retrieved — any reply invents
            return not _grounded(r, hits)
        return False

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
                 f"Fact: {f.text_en or f.text_am}\n\n"
                 f"Answer the question using only the fact. "
                 f"Answer in English."}],
                model=config.MODEL or config.MODEL_EN).strip()
        except Exception:
            reply = ""
        if not bad(reply):
            return {"reply": reply}
    return {"reply": "", "escalated": True}


def _translate_node(state: S, store: KnowledgeStore) -> dict:
    # deterministic nodes already wrote the Amharic — slugs, names and
    # numbers stay verbatim (the small model would transliterate them)
    if state.get("reply_am"):
        return {"reply": state["reply_am"]}
    reply = _to_amharic(state["reply"])
    hits = state.get("hits") or []
    if not reply:
        # translation failed — the stored Amharic answer is still safe
        reply = hits[0].text_am if hits and hits[0].text_am else state["reply"]
    if _degenerate(reply):
        am_hit = hits[0].text_am if hits and hits[0].text_am else ""
        if am_hit:
            return {"reply": am_hit}
        return {"reply": ESCALATE["am"], "escalated": True}
    return {"reply": reply}


def _escalate_node(state: S, store: KnowledgeStore) -> dict:
    return {"reply": ESCALATE[state.get("lang", "en")],
            "escalated": True}


def _build_graph(store: KnowledgeStore):
    from langgraph.graph import END, StateGraph
    g = StateGraph(S)
    for name, fn in (("route", _route_node), ("search_knowledge", _search_node),
                     ("list_orgs", _orgs_node), ("find_orgs", _find_node),
                     ("org_details", _detail_node),
                     ("generate", _generate_node), ("guard", _guard_node),
                     ("translate", _translate_node),
                     ("escalate", _escalate_node)):
        g.add_node(name, lambda s, _f=fn: _f(s, store))
    g.set_entry_point("route")
    g.add_conditional_edges("route", lambda s: s["action"],
                          {"search_knowledge": "search_knowledge",
                           "list_orgs": "list_orgs",
                           "find_orgs": "find_orgs",
                           "org_details": "org_details",
                           "escalate": "escalate"})
    g.add_edge("search_knowledge", "generate")
    for det in ("list_orgs", "find_orgs", "org_details"):
        g.add_edge(det, "guard")          # deterministic — no LLM needed
    g.add_edge("generate", "guard")
    g.add_conditional_edges(
        "guard",
        lambda s: ("escalate" if s.get("escalated")
                   else "translate" if s.get("lang") == "am" else "end"),
        {"escalate": "escalate", "translate": "translate", "end": END})
    g.add_edge("translate", END)
    g.add_edge("escalate", END)
    return g.compile()


def _classic(user_msg: str, store: KnowledgeStore, history: list | None,
             lang: str) -> dict:
    """Fallback when langgraph can't run — retrieve once, answer once.
    Same honesty rules, none of the graph's retry/translate stages."""
    hits = store.search(user_msg)
    ctx = _ctx(hits)
    messages = [{"role": "system", "content":
                 _SYSTEM + (f"\n\nContext:\n{ctx}" if ctx else
                            "\n\nNo matching facts were found.")}]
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
             (hits[0].text_am if hits and hits[0].text_am else reply))
    elif not reply:
        reply = ESCALATE["en"]
    return {"answer": reply, "lang": lang, "escalated": escalated,
            "model": config.MODEL or config.MODEL_EN,
            "sources": [f.id for f in hits]}


def answer(user_msg: str, store: KnowledgeStore,
           history: list | None = None, focus: str | None = None) -> dict:
    """`focus` = the org this session is drilling into — set by the
    caller from a previous turn's focus, overridden when the user
    names a different org."""
    lang = detect_lang(user_msg)
    try:
        out = _build_graph(store).invoke(
            {"question": user_msg, "history": history or [],
             "lang": lang, "escalated": False, "focus": focus or ""})
        reply = out.get("reply") or ESCALATE[lang]
        return {"answer": reply, "lang": lang,
                "escalated": bool(out.get("escalated")),
                "model": config.MODEL or config.MODEL_EN,
                "tool": out.get("tool", ""),
                "focus": out.get("focus") or "",
                "sources": [f.id for f in out.get("hits") or []]}
    except Exception:
        log.exception("graph failed — classic pipeline")
        return _classic(user_msg, store, history, lang)
