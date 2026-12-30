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
from agent.prompts import ASK_SCHEMA, ASK_SYSTEM, KIND_LABEL

_SEARCH_FIELDS = ("area", "bedrooms", "make", "model")


def _card(r: dict) -> str:
    bits = [r.get("title") or r.get("description", "")[:60]]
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

        if not self.filters["kind"]:
            reply = ("What are you looking for — a house to rent, "
                     "a car to rent, or a car to buy?")
        elif not self.filters.get("area") and not \
                data.get("search_now") and not data.get("wider"):
            reply = (f"Looking for a {KIND_LABEL[self.filters['kind']]}. "
                     "Which area or neighbourhood? (or say 'anywhere')")
        else:
            reply = self._search()

        self.history.append({"role": "assistant", "content": reply})
        return reply
