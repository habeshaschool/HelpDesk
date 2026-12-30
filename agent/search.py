"""Ask agent — open to anyone, no login. Listens, narrows the
search (kind → area → extras), then queries the store and formats
matches. The LLM only extracts intent; code decides when to search.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import store
from agent import llm
from agent.post import _extract_json
from agent.prompts import (ASK_RESPOND, ASK_SCHEMA, ASK_SYSTEM,
                           KIND_LABEL)

_SEARCH_FIELDS = ("area", "bedrooms", "make", "model")

# city-level names — listings store neighbourhoods, so these
# mean "don't filter by place", not a substring to match
_CITY_WORDS = {"addis ababa", "addis", "aa"}

# words that can actually pin a kind — if llama returns a kind
# but the message has none of these, it guessed
_KIND_WORDS = {"house", "houses", "home", "apartment", "villa",
               "condo", "car", "cars", "vehicle", "auto",
               "bedroom", "bedrooms", "studio", "flat",
               "office", "land", "property"}


def _kind_is_a_guess(text: str, data: dict) -> bool:
    """True when llama returned a kind but the message gives it
    no basis — 'rent', 'i want to rent', 'something to buy'.
    A make/model or a kind word is basis; neither means guess."""
    if not data.get("kind"):
        return False
    if data.get("make") or data.get("model"):
        return False                    # 'toyota for sale' is real
    words = set(re.sub(r"[^a-z ]", "", text.lower()).split())
    return not (words & _KIND_WORDS)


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
        out = _extract_json(llm.chat(msgs, json_mode=True))
        return {**ASK_SCHEMA, **{k: v for k, v in out.items()
                                 if k in ASK_SCHEMA}}

    def _respond(self) -> str:
        """Extraction found nothing (or it's a question about the
        conversation) — let the model phrase the reply with the
        filters AND last shown listings as context."""
        shown = [{"title": r.get("title"), "area": r.get("area"),
                  "price": r.get("price"), "contact": r.get("contact")}
                 for r in self.last_results[:6]]
        msgs = [
            {"role": "system", "content": ASK_RESPOND},
            {"role": "user",
             "content": (f"Filters so far: {json.dumps(self.filters)}\n"
                         f"Listings last shown: {json.dumps(shown)}\n\n"
                         "Conversation:\n" +
                         "\n".join(f"{m['role']}: {m['content']}"
                                   for m in self.history[-12:]))},
        ]
        t = llm.chat(msgs, max_tokens=80).strip()
        if not t or t.startswith("{"):
            t = "Could you say that another way?"
        return t

    def _search_all(self, group: str | None = None) -> str:
        """'What do you have' — summarise what's available per
        service and ask which they want, rather than dumping
        raw cards. group='rent'/'sell' limits the catalogue."""
        kinds = [k for k in store.KIND_TABLES
                 if not group or k.endswith(f"_{group}")]
        counts = []
        self.last_results = []
        for kind in kinds:
            rows = store.search(kind, limit=10000)
            self.last_results += rows
            if rows:
                label = KIND_LABEL[kind] + ("" if len(rows) == 1
                                          else "s")
                counts.append(f"{len(rows)} {label}")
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
        guessed = _kind_is_a_guess(text, data)
        if guessed:
            data["kind"] = None          # don't trust a guess
        for f in _SEARCH_FIELDS + ("kind",):
            if data.get(f):
                self.filters[f] = data[f]
        # 'addis ababa' is the city — listings store neighbourhoods,
        # so it means 'everywhere', not a filter
        if (self.filters.get("area") or "").lower().strip() \
                in _CITY_WORDS:
            self.filters["area"] = None
            data["search_now"] = True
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
            g = data.get("browse_group")
            reply = self._search_all(
                g if g in ("rent", "sell") else None)
        elif data.get("wrong_kind") and not self.filters["kind"]:
            reply = ("You're right — I shouldn't have guessed. "
                     "What are you looking for — a house to rent, "
                     "a house to buy, a car to rent, or a car "
                     "to buy?")
        elif data.get("question") or \
                (not actionable and not guessed):
            # a question about the conversation/listings, or input
            # the pipeline can't use — the model writes the reply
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
