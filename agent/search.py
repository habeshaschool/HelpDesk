"""Ask agent — open to anyone, no login. Listens, narrows the
search (kind → area → extras), then queries the store and formats
matches. The LLM only extracts intent; code decides when to search.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import store
from agent import llm
from agent.post import _extract_json
from agent.prompts import (ASK_RESPOND, ASK_SCHEMA, ASK_SYSTEM,
                           KIND_LABEL)

_SEARCH_FIELDS = ("area", "bedrooms", "make", "model")


def _card(r: dict) -> str:
    bits = [r.get("title") or r.get("description", "")[:60]
            or "listing"]
    for k in ("bedrooms", "make", "model", "year", "mileage",
              "area", "price", "contact"):
        if r.get(k):
            bits.append(f"{k}: {r[k]}")
    return "  · " + " | ".join(bits)


class SearchSession:
    """One search conversation — anonymous, keyed by a cookie."""

    def __init__(self):
        self.filters: dict = {"kind": None}
        self.history: list[dict] = []
        self.last_results: list[dict] = []

    def _extract(self) -> dict:
        msgs = [
            {"role": "system", "content": ASK_SYSTEM},
            {"role": "user",
             "content": (f"Already known: "
                         f"{json.dumps(self.filters)}\n\n"
                         "Conversation:\n" +
                         "\n".join(f"{m['role']}: {m['content']}"
                                   for m in self.history[-12:]))},
        ]
        out = _extract_json(llm.chat(msgs))
        return {**ASK_SCHEMA, **{k: v for k, v in out.items()
                                 if k in ASK_SCHEMA}}

    def _respond(self) -> str:
        """Extraction found nothing — let the model phrase the
        reply so the agent never goes blank on odd input."""
        msgs = [
            {"role": "system", "content": ASK_RESPOND},
            {"role": "user",
             "content": ("Already known: "
                         f"{json.dumps(self.filters)}\n\n"
                         "Conversation:\n" +
                         "\n".join(f"{m['role']}: {m['content']}"
                                   for m in self.history[-12:]))},
        ]
        t = llm.chat(msgs, max_tokens=80).strip()
        if not t or t.startswith("{"):
            t = "Could you say that another way?"
        return t

    def _search_all(self) -> str:
        """'What do you have' — summarise what's available per
        service and ask which they want, rather than dumping
        raw cards."""
        counts = []
        for kind in store.KIND_TABLES:
            rows = store.search(kind, limit=11)
            self.last_results += rows
            if rows:
                n = len(rows)
                label = KIND_LABEL[kind] + ("" if n == 1 else "s")
                counts.append(f"{n}+ {label}" if n > 10
                              else f"{n} {label}")
        if not counts:
            return "No listings yet — be the first to post one!"
        return ("Right now we have " + ", ".join(counts) +
                ". Which are you interested in — and in what "
                "area?")

    def _search(self) -> str:
        rows = store.search(
            self.filters["kind"],
            area=self.filters.get("area") or "",
            bedrooms=self.filters.get("bedrooms") or "",
            make=self.filters.get("make") or "",
            model=self.filters.get("model") or "")
        self.last_results = rows
        if not rows:
            return ("Nothing matches yet. Want me to widen the "
                    "search — different area, or all kinds?")
        head = f"Found {len(rows)}:\n"
        return head + "\n".join(_card(r) for r in rows)

    def step(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        data = self._extract()
        for f in _SEARCH_FIELDS + ("kind",):
            if data.get(f):
                self.filters[f] = data[f]
        if data.get("wider"):
            self.filters["area"] = None   # "anywhere" drops the
                                          # place filter only
        # "I didn't say house, I meant car" — llama may flag
        # wrong_kind AND supply the real kind in one message;
        # only reset when no replacement kind came with it
        if data.get("wrong_kind") and not data.get("kind"):
            self.filters["kind"] = None

        actionable = any(data.get(k) for k in
                         _SEARCH_FIELDS + ("search_now", "wider",
                                           "kind"))
        if data.get("browse_all"):
            reply = self._search_all()
        elif data.get("wrong_kind") and not self.filters["kind"]:
            reply = ("You're right — I shouldn't have guessed. "
                     "What are you looking for — a house to rent, "
                     "a house to buy, a car to rent, or a car "
                     "to buy?")
        elif not actionable:
            # extraction gave nothing the pipeline can use —
            # let the model respond naturally instead of repeating
            reply = self._respond()
        elif not self.filters["kind"]:
            reply = ("What are you looking for — a house to rent, "
                     "a house to buy, a car to rent, or a car "
                     "to buy?")
        elif not self.filters.get("area") and not \
                data.get("search_now") and not data.get("wider"):
            reply = (f"Looking for a {KIND_LABEL[self.filters['kind']]}. "
                     "Which area or neighbourhood? (or say 'anywhere')")
        else:
            reply = self._search()

        self.history.append({"role": "assistant", "content": reply})
        return reply
