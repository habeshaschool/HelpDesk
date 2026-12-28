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
        "FAQ context below. If the context doesn't cover it, say "
        "\"I don't know — I'll escalate this to a human agent.\" "
        "Be short, clear, and polite. Always answer in the user's language."
    ),
}

_ESCALATE_RE = re.compile(
    r"አላውቅም|don't know|do not know|escalat|ሰው ወኪል"
    r"|matching question|no matching|don't see|do not see", re.I)

ESCALATE = {
    "am": "ይቅርታ፣ በዚህ ጥያቄ ላይ መልስ አላገኘሁም። ጥያቄዎን ለሰው ወኪል አስተላልፌዋለሁ።",
    "en": "Sorry, I couldn't find an answer to that. I've escalated your "
          "question to a human agent.",
}


def answer(user_msg: str, store: FaqStore, model: str | None = None,
           history: list | None = None) -> dict:
    lang = detect_lang(user_msg)
    hits = store.search(user_msg)

    ctx = "\n\n".join(
        f"Q: {f.q_am if lang == 'am' else f.q_en}\n"
        f"A: {f.a_am if lang == 'am' else f.a_en}"
        for f in hits)

    messages = [{"role": "system",
                 "content": SYSTEM[lang] +
                 (f"\n\nFAQ context:\n{ctx}" if ctx else
                  "\n\nNo matching FAQ entries were found.")}]
    messages += (history or [])[-8:]
    messages.append({"role": "user", "content": user_msg})

    mdl = config.MODEL or (config.MODEL_AM if lang == "am" else config.MODEL_EN)
    try:
        reply = llm.chat(messages, model=mdl).strip()
    except Exception:
        log.exception("llm call failed")
        reply = ""

    # small models sometimes decline despite a matching FAQ — retry once
    # with ONLY the best entry so the model can't echo meta-commentary
    if hits and reply and _ESCALATE_RE.search(reply):
        f = hits[0]
        retry = [{"role": "system", "content": SYSTEM[lang]},
                 {"role": "user", "content":
                  f"Question: {user_msg}\n\n"
                  f"Fact: {f.a_am if lang == 'am' else f.a_en}\n\n"
                  f"Answer the question using only the fact. Same language."}]
        try:
            reply = llm.chat(retry, model=mdl).strip()
        except Exception:
            reply = ""

    escalated = not hits or not reply or bool(_ESCALATE_RE.search(reply))
    if not reply:
        # small models occasionally emit nothing — one retry, then escalate
        try:
            reply = llm.chat(messages, model=mdl).strip()
        except Exception:
            reply = ""
    if not reply:
        reply = ESCALATE[lang]

    return {"answer": reply, "lang": lang,
            "escalated": escalated, "model": mdl,
            "sources": [f.id for f in hits]}
