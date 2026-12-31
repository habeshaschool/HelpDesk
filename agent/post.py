"""Posting agent — interviews a logged-in poster until the required
fields are complete, resolves the contact fallback, confirms, then
persists via the store. The LLM only extracts; code drives the flow.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import store
from agent import llm
from agent.prompts import (ASK, KIND_LABEL, OPTIONAL, POST_SCHEMA,
                           POST_SYSTEM, REQUIRED)


def _ttl_seconds() -> float:
    try:
        days = float(store.get_setting("post_ttl_days", "7"))
    except ValueError:
        days = 7
    if days <= 0:                    # negative TTL = instant delete
        days = 7
    return days * 86400


def _extract_json(text: str) -> dict:
    """Pull the first {...} block out of a reply — 8B models often
    wrap JSON in prose."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


class PostSession:
    """One posting conversation for one user."""

    def __init__(self, kind: str, user: dict):
        if kind not in store.KIND_TABLES:
            raise ValueError(f"unknown kind: {kind}")
        self.kind = kind
        self.user = user
        self.fields: dict = {}
        self.stage = "collect"      # collect → contact → confirm → done
        self.history: list[dict] = []

    # ---------- llm ----------

    def _extract(self) -> dict:
        known = {k: v for k, v in self.fields.items() if v}
        msgs = [
            {"role": "system",
             "content": POST_SYSTEM.format(
                 kind_label=KIND_LABEL[self.kind],
                 required=", ".join(REQUIRED[self.kind]),
                 optional=", ".join(OPTIONAL[self.kind]))},
            {"role": "user",
             "content": (f"Already known: {json.dumps(known)}\n\n"
                         f"Conversation:\n" +
                         "\n".join(f"{m['role']}: {m['content']}"
                                   for m in self.history[-12:]))},
        ]
        out = _extract_json(llm.chat(msgs, json_mode=True))
        return {**POST_SCHEMA, **{k: v for k, v in out.items()
                                 if k in POST_SCHEMA}}

    # ---------- flow ----------

    def _missing(self) -> list[str]:
        return [f for f in REQUIRED[self.kind]
                if not self.fields.get(f)]

    def _summary(self) -> str:
        lines = [f"{k.replace('_', ' ')}: {v}"
                 for k, v in self.fields.items() if v]
        return "Here's the listing:\n" + "\n".join(lines)

    def step(self, text: str) -> str:
        """One user message in → one agent reply out."""
        if self.stage == "done":
            return ("That listing is already posted — start a new "
                    "session to post another.")
        self.history.append({"role": "user", "content": text})
        data = self._extract()
        self.fields.update({k: v for k, v in data.items() if v and
                            k not in ("use_own_contact", "confirmed")})

        if self.stage == "confirm" and data.get("confirmed"):
            return self._post()
        if data.get("use_own_contact"):
            self.fields["contact"] = (self.user.get("phone") or
                                      self.user.get("email"))

        missing = self._missing()
        # don't burn a round-trip just for a description —
        # synthesize one from the fields we do have
        if missing == ["description"]:
            bits = [self.fields.get("bedrooms", ""),
                    KIND_LABEL[self.kind],
                    f"in {self.fields['area']}",
                    f"at {self.fields['price']}"]
            self.fields["description"] = " ".join(
                b for b in bits if b)
            missing = []

        if missing:
            self.stage = "collect"
            ask = ASK[missing[0]]
            rest = f" (still need: {', '.join(missing[1:])})" \
                if len(missing) > 1 else ""
            reply = ask + rest
        elif not self.fields.get("contact"):
            self.stage = "contact"
            own = self.user.get("phone") or self.user.get("email")
            reply = (self._summary() +
                     f"\n\nShould interested people reach you at "
                     f"{own} — or do you want to give a different "
                     f"phone or email?")
        elif self.stage != "confirm":
            self.stage = "confirm"
            reply = (self._summary() +
                     "\n\nShall I post it? Say yes to publish, "
                     "or tell me what to change.")
        else:                                    # confirm, unclear answer
            reply = ("Just say yes to post it — or tell me which "
                     "field to change.")

        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _post(self) -> str:
        # geo: one canonical hit from the truth table wins;
        # ambiguous or unknown places store as typed
        for key in ("city", "area"):
            hits = store.resolve_place(self.fields.get(key, ""))
            if len(hits) == 1:
                self.fields.update(hits[0])
                break
        self.fields["country"] = self.fields.get("country") or \
            config.COUNTRY
        cur = (self.fields.get("currency") or "").upper()
        self.fields["currency"] = cur if re.fullmatch(
            r"[A-Z]{3}", cur) else config.CURRENCY
        self.fields["contact"] = store.norm_phone(
            self.fields.get("contact") or "")
        self.fields.update(user_id=self.user["id"],
                           created=time.time(),
                           expires=time.time() + _ttl_seconds(),
                           title=self.fields.get("title") or
                           self.fields["description"][:60])
        rid = store.insert_listing(self.kind, self.fields)
        self.stage = "done"
        ttl = store.get_setting("post_ttl_days", "7")
        reply = (f"Posted — listing #{rid} is live. It will be "
                 f"removed automatically after {ttl} days.")
        self.history.append({"role": "assistant", "content": reply})
        return reply
