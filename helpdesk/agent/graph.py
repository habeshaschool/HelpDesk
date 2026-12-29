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

from .. import config
from . import llm, prompts, tools
from .detect import detect_lang
from .knowledge import KnowledgeStore, _rtokens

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


# demonstratives + singular org = the FOCUSED org, never the list
_THIS_ORG = re.compile(r"\b(this|that|the)\s+org\b", re.I)
_HUMAN_Q = re.compile(
    r"(talk|speak|connect|chat).*(human|agent|person|someone|real|staff)"
    r"|ሰው\s*ጋር|ወኪል|ሰራተኛ|አገልጋይ", re.I)

# lexical fallback — used only when the LLM router can't answer
_ORG_Q = re.compile(
    r"list\b.{0,15}(orgs?|organizations?|companies|names)"
    r"|which\b.{0,15}(orgs?|organizations?|companies|businesses)"
    r"|what\b.{0,25}(orgs?|organizations?|companies|businesses)"
    r"|(orgs?|organizations?|companies)\b.{0,10}(are|do you|\bon\b|here|registered|available|supported)"
    r"|ድርጅቶች|ድርጅት", re.I)
_DETAIL_Q = re.compile(
    r"phone|contact|number|call\b|reach|email|address|located|location|"
    r"where is|hours|open|schedule|url|website|site\b|link|page|"
    r"ስልክ|አድራሻ|ቦታ|ሰዓት|ይገኛል|ያግኙ|ድረገጽ", re.I)
_FIND_Q = re.compile(
    r"\b(near|nearby|around|close to|looking for|find|any|need an?|"
    r"is there|are there|show me|search)\b"
    r"|አካባቢ|አቅራቢያ|አለ\b|አሉ\b|አለኝ|እፈልጋለሁ", re.I)

_TOOLS = {"list_orgs", "find_orgs", "org_details",
          "search_knowledge", "escalate"}


def _llm_route(q: str, focus: str) -> str:
    """One-shot tool classification — TribalPilot style: routing
    lives in the ROUTE prompt, the model answers with a word."""
    try:
        out = llm.chat(
            [{"role": "user", "content":
              prompts.ROUTE.format(focus=focus or "none", question=q)}],
            model=config.MODEL or config.MODEL_EN,
            max_tokens=12).strip().lower()
    except Exception:
        return ""
    for t in _TOOLS:
        if t in out:
            return t
    return ""


def _lexical_route(q: str, named: bool, focus: str) -> str:
    """Regex fallback for when the router model is down — covers the
    unambiguous phrasings, everything else defaults to knowledge."""
    if _ORG_Q.search(q) and not _THIS_ORG.search(q):
        return "list_orgs"
    if _DETAIL_Q.search(q) and (named or focus):
        return "org_details"
    if _FIND_Q.search(q) and not focus:
        return "find_orgs"
    return "search_knowledge"


def _route_node(state: S, store: KnowledgeStore) -> dict:
    """Hard safety rules → LLM one-shot router (ROUTE prompt) →
    lexical fallback → search_knowledge.

    `focus` is the drill-down org: a named org wins, otherwise the
    session pin carries over."""
    q = state["question"]
    named = tools.named_org(q)
    focus = (named or {}).get("slug") or state.get("focus") or ""
    if _HUMAN_Q.search(q):            # humans always escalate —
        t = "escalate"                # never trust a model with this
    elif len(_rtokens(q)) < 2:
        # contentless fragment — no retrieval, no router call; the
        # escalate node turns it into a clarifying reply
        t = "search_knowledge"
    elif tools.sector_mismatch(q, focus):
        # 'i need a house to rent' while pinned to a health org —
        # the user moved on; new directory search, not an org question
        t = "find_orgs"
    else:
        # the LLM router sees the focus org — 'any other than X?'
        # is a directory question, not a question ABOUT X
        t = (_llm_route(q, focus)
             or _lexical_route(q, bool(named), focus))
    # a demonstrative never lists the directory no matter what the
    # router guessed — 'this org' is focus-scoped by definition
    if t == "list_orgs" and _THIS_ORG.search(q):
        t = "search_knowledge"
    return {"action": t, "tool": t, "focus": focus}


def _search_node(state: S, store: KnowledgeStore) -> dict:
    # contentless fragments ("and?", "ok?") get no retrieval — e5's
    # compressed band gives empty queries ~0.8 cosine anyway, so a
    # fragment would "match" an unrelated fact and answer nonsense
    if len(_rtokens(state["question"])) < 2:
        return {"hits": [], "context": "No matching facts were found."}
    hits, ctx = tools.knowledge_search(state["question"], store,
                                       state.get("focus", ""))
    return {"hits": hits, "context": ctx}


def _orgs_node(state: S, store: KnowledgeStore) -> dict:
    out = tools.list_orgs()
    return {"hits": [], "reply": out["reply"],
            "reply_am": out["reply_am"], "context": out["context"]}


def _find_node(state: S, store: KnowledgeStore) -> dict:
    """Directory lookup — a miss is a natural answer, not a failure."""
    out = tools.directory_search(state["question"],
                                 state.get("focus", ""))
    r = {"hits": [], "reply": out["reply"], "reply_am": out["reply_am"]}
    if out.get("focus"):
        r["focus"] = out["focus"]
    return r


def _detail_node(state: S, store: KnowledgeStore) -> dict:
    if not state.get("focus"):
        # 'where is it located?' with no org in play — the antecedent
        # is missing, so ask for it rather than report 'no records'
        return {"hits": [],
                "reply": "Which business are you asking about?",
                "reply_am": "ስለ የትኛው ድርጅት ነው የምትጠይቁት?",
                "escalated": False}
    out = tools.org_details(state["focus"])
    if not out:
        return {"reply": "", "escalated": True}
    return {"hits": [], "reply": out["reply"], "reply_am": out["reply_am"]}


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
        if not r:
            return True
        if not knowledge_q:
            # deterministic nodes (org cards, lists) write trusted
            # text — a 6-card list trips _degenerate on structure
            return False
        if _ESCALATE_RE.search(r) or _degenerate(r) \
                or _mostly_ethiopic(r):
            return True
        if not hits:
            return True          # nothing retrieved — reply invents
        return not _grounded(r, hits)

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
    """Three kinds of 'no answer': an explicit human request always
    tickets; a miss on a KNOWN org tickets so the owner learns what
    customers ask; a miss with no org in play is just 'no record
    yet' — a search gap isn't a support case."""
    lang = state.get("lang", "en")
    if state.get("action") == "escalate":
        return {"reply": ESCALATE[lang], "escalated": True}
    # a contentless fragment ("and?", "ok?") isn't a question —
    # ask for more instead of filing noise as a ticket
    if len(_rtokens(state["question"])) < 2:
        en = "Could you tell me a bit more about what you need?"
        am = "ምን እርዳዎት? ትንሽ ዝርዝር ካልኩኝ እረዳዎታለሁ።"
        return {"reply": am if lang == "am" else en, "escalated": False}
    focus = state.get("focus") or ""
    if focus:
        name = tools.org_name(focus)
        en = (f"I don't have that information about {name} yet — "
              "I've passed your question to their team.")
        am = (f"ስለ {name} ያ መረጃ የለኝም — ጥያቄዎን ለእነርሱ አስተላልፌያለሁ።")
        return {"reply": am if lang == "am" else en, "escalated": True}
    en = ("I don't have that in my records yet — businesses add "
          "details as they train me.")
    am = "ስለዚያ መዝገብ የለኝም — ድርጅቶች መረጃቸውን ሲያስገቡ ይገኛል።"
    return {"reply": am if lang == "am" else en, "escalated": False}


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
    ctx = tools.facts_context(hits)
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
                "sources": [f.id for f in out.get("hits") or []
                            if f.id != "org-profile"]}
    except Exception:
        log.exception("graph failed — classic pipeline")
        return _classic(user_msg, store, history, lang)
