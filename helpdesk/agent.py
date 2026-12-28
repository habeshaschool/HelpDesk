"""Helpdesk agent: detect language → retrieve FAQs → grounded answer.

Honesty rule (borrowed from TribalPilot): the agent answers only from
injected FAQ context; if nothing matches it escalates instead of
inventing policy.
"""
from __future__ import annotations

import logging
import re

from . import config, llm
from .detect import detect_lang
from .knowledge import FaqStore

log = logging.getLogger(__name__)

SYSTEM = {
    "am": (
        "አንተ የሀገር በቂ የደንበኞች ድጋፍ ረዳት ነህ። ከታች ካለው እውነታ መረጃ ብቻ መልስ ስጥ። "
        "እውነታው ከጥያቄው ጋር የሚዛመድ ከሆነ መልስ ስጥ — አትምል 'አላውቅም'። "
        "እውነታው ሙሉ በሙሉ ካልተዛመደ ብቻ 'አላውቅም — ለሰው ወኪል አስተላልፋለሁ' በል። "
        "አጭር፣ ግልጽ እና ትሑት መልስ ስጥ። መልስህ ሁሌ በአማርኛ ይሁን።"
    ),
    "en": (
        "You are a capable customer-support agent. Answer ONLY from the "
        "FAQ context below. If the context merely discusses a related "
        "topic but does NOT contain the specific fact asked, say "
        "\"I don't know — I'll escalate this to a human agent.\" "
        "Never invent facts, numbers, names, or promises. "
        "Be short, clear, and polite. Always answer in the user's language."
    ),
}

# used on the Amharic path — we translate the reply ourselves, so the
# model MUST stay in English (free Amharic generation degenerates)
_EN_SYSTEM = (
    "You are a capable customer-support agent. Answer ONLY from the "
    "FAQ context below. If the context merely discusses a related "
    "topic but does NOT contain the specific fact asked, say "
    "\"I don't know — I'll escalate this to a human agent.\" "
    "Never invent facts, numbers, names, or promises. "
    "Be short, clear, and polite. Always answer in English.")

def _grounded(reply: str, hits: list) -> bool:
    """Retrieval can surface a *related* FAQ that lacks the fact asked.
    Require the reply to share real content words with the context —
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


_ESCALATE_RE = re.compile(
    r"አላውቅም|don't know|do not know|escalat|ሰው ወኪል"
    r"|matching question|no matching|don't see|do not see"
    r"|don'?t have (any )?(information|info|data|details|record)"
    r"|no information|not able to|unable to|not sure", re.I)

ESCALATE = {
    "am": "ይቅርታ፣ በዚህ ጥያቄ ላይ መልስ አላገኘሁም። ጥያቄዎን ለሰው ወኪል አስተላልፌዋለሁ።",
    "en": "Sorry, I couldn't find an answer to that. I've escalated your "
          "question to a human agent.",
}

_TRANSLATE_SYS = (
    "Translate the following customer-support answer into natural, "
    "fluent Amharic. Output ONLY the Amharic translation — no English, "
    "no commentary, no repetition.")


def _degenerate(text: str) -> bool:
    """Small AM models can collapse into repeated pseudo-words. Detect
    low lexical variety or a single token dominating the output."""
    toks = text.split()
    if len(toks) < 8:
        return False
    uniq = len(set(toks))
    return uniq / len(toks) < 0.45


def _to_amharic(en_text: str) -> str:
    """Translate an English answer into Amharic via the AM model's
    translation path (reliable) rather than free generation (unreliable)."""
    try:
        out = llm.chat([
            {"role": "system", "content": _TRANSLATE_SYS},
            {"role": "user", "content": en_text}],
            model=config.MODEL or config.MODEL_AM,
            max_tokens=600).strip()
    except Exception:
        return ""
    return "" if _degenerate(out) else out


def answer(user_msg: str, store: FaqStore,
           history: list | None = None) -> dict:
    lang = detect_lang(user_msg)
    hits = store.search(user_msg)
    am = lang == "am"

    # the AM model generates unreliably but translates well — for Amharic
    # chats we answer in English with the stronger model, then translate.
    # Context always prefers the EN side, falling back to AM — AM-taught
    # rows with no EN text still ground the model.
    mdl = config.MODEL or config.MODEL_EN
    ctx = "\n\n".join(f"Q: {f.q_en or f.q_am}\nA: {f.a_en or f.a_am}"
                      for f in hits)
    messages = [{"role": "system",
                 "content": (_EN_SYSTEM if am else SYSTEM["en"]) +
                 (f"\n\nFAQ context:\n{ctx}" if ctx else
                  "\n\nNo matching FAQ entries were found.")}]
    messages += (history or [])[-8:]
    messages.append({"role": "user", "content": user_msg})
    try:
        reply = llm.chat(messages, model=mdl).strip()
    except Exception:
        log.exception("llm call failed")
        reply = ""

    # retry once with ONLY the best entry when the model declined or
    # degenerated — the 8B also collapses on direct Amharic generation,
    # so the retry prompt stays strictly English and gets translated
    lang_instr = ("Answer in English." if am
                  else "Answer in the user's language.")
    if hits and reply and (_ESCALATE_RE.search(reply)
                           or _degenerate(reply)
                           or not _grounded(reply, hits)):
        f = hits[0]
        retry = [{"role": "system", "content":
                  _EN_SYSTEM if am else SYSTEM["en"]},
                 {"role": "user", "content":
                  f"Question: {user_msg}\n\n"
                  f"Fact: {f.a_en or f.a_am}\n\n"
                  f"Answer the question using only the fact. {lang_instr}"}]
        try:
            reply = llm.chat(retry, model=mdl).strip()
        except Exception:
            reply = ""

    escalated = (not hits or not reply
                 or bool(_ESCALATE_RE.search(reply))
                 or (hits and not _grounded(reply, hits)))
    if not reply:
        try:
            reply = llm.chat(messages, model=mdl).strip()
        except Exception:
            reply = ""
    if am:
        if not reply or escalated:
            reply = ESCALATE["am"]
        else:
            am_reply = _to_amharic(reply)
            reply = am_reply or (hits[0].a_am or reply if hits else reply)
    elif not reply:
        reply = ESCALATE[lang]

    return {"answer": reply, "lang": lang,
            "escalated": escalated, "model": mdl,
            "sources": [f.id for f in hits]}
