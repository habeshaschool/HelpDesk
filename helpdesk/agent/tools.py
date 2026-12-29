"""Tools — the only way agent nodes touch the store.

TribalPilot convention: each tool is a thin deterministic wrapper
returning display-ready text (replies in both languages where the
node shouldn't generate). Keeping them out of graph.py leaves nodes
as pure orchestration — and the same functions become the @tool
registry if the LLM-chained calling loop ever lands.
"""
from __future__ import annotations

from .. import store as _store
from .knowledge import Fact, KnowledgeStore, get_store


def named_org(question: str) -> dict | None:
    """Does the question name a registered org?"""
    return _store.match_org(question)


def org_name(slug: str) -> str:
    """Display name for a slug — used to personalize replies."""
    o = _store.org_profile(slug)
    return (o or {}).get("name") or slug


def sector_mismatch(question: str, focus: str) -> bool:
    """The query names a kind of business the focused org isn't —
    'i need a house to rent' while pinned to a health app means the
    user moved on to a new directory search, not a question to them.
    Vocabulary groups, not cosine — e5 can't separate these."""
    qg = _store._sector_groups(question)
    if not qg or not focus:
        return False
    cat = (_store.org_profile(focus) or {}).get("category", "")
    return not (qg & _store._sector_groups(cat))


# ── knowledge search ────────────────────────────────────────────────

def _profile_fact(focus: str) -> Fact | None:
    """The org's directory profile as a synthetic fact — url/phone/
    hours live in orgs, not knowledge; without this the model can
    contradict the profile card ('no url exists' vs the real url)."""
    o = _store.org_profile(focus)
    if not o:
        return None
    bits = [f"{k.title()}: {o[k]}" for k in
            ("phone", "area", "address", "hours", "url") if o.get(k)]
    if not bits:
        return None
    text = f"{o['name'] or o['slug']} — " + " · ".join(bits)
    return Fact(id="org-profile", category="profile",
                text_en=text, text_am=text)


def facts_context(hits: list) -> str:
    """Retrieved knowledge for the prompt — every row is a bare fact
    (service, price, discount bullet), never a Q&A scaffold."""
    return "\n".join(f"• {f.text_en or f.text_am}" for f in hits)


def knowledge_search(question: str, store: KnowledgeStore,
                     focus: str = "") -> tuple[list, str]:
    """Retrieve facts for a question — the focused org's store when
    drilling down, plus the profile fact so generation never
    contradicts the directory card."""
    s = get_store(focus) if focus else store
    hits = s.search(question)
    if focus:
        pf = _profile_fact(focus)
        if pf:
            hits = hits + [pf]
    return hits, facts_context(hits) or "No matching facts were found."


# ── directory tools ─────────────────────────────────────────────────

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


def list_orgs() -> dict:
    """Every registered org as a card list — deterministic data, the
    LLM would only mangle it; both languages emitted directly."""
    rows = [r for r in _store.org_rows() if r["slug"] != "default"]
    lst = "\n".join(_org_card(r) for r in rows)
    en = ("Organizations on this platform:\n" + lst
          if rows else "No organizations are registered yet.")
    am = ("በዚህ መድረክ ላይ የተመዘገቡ ድርጅቶች፦\n" + lst
          if rows else "እስካሁን የተመዘገበ ድርጅት የለም።")
    return {"reply": en, "reply_am": am, "context": en, "rows": rows}


def directory_search(question: str, focus: str = "") -> dict:
    """'Hotels with a discount near Bole' — cross-org semantic search
    over profiles AND their knowledge, returning org cards with
    contact + the fact that matched. A miss is an honest answer,
    not a failure."""
    rows = _store.search_directory(question)
    if not rows:
        topic = next(iter(_store.sector_terms(question)), "")
        en = (f"I don't have any {topic} registered yet — "
              "new businesses appear as they sign up."
              if topic else
              "I don't have anything like that registered yet — "
              "new businesses appear as they sign up.")
        am = (f"ስለ {topic} መዝገብ የለኝም — አዲስ ድርጅቶች ሲመዘገቡ ይታያሉ።"
              if topic else
              "ስለዚያ መዝገብ የለኝም — አዲስ ድርጅቶች ሲመዘገቡ ይታያሉ።")
        return {"reply": en, "reply_am": am, "rows": []}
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
    return {"reply": en, "reply_am": am, "rows": rows,
            "focus": rows[0]["slug"] if single else focus}


def org_details(focus: str) -> dict | None:
    """Profile card for the focused/named org — the phone-number and
    location questions a directory exists to answer."""
    o = _store.org_profile(focus) if focus else None
    if not o:
        return None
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
    return {"reply": en, "reply_am": am, "profile": o}
