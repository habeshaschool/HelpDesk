"""Ask agent — open to anyone, no login. A real tool-calling
agent: llama reads the conversation and CALLS tools (search,
browse); code validates the args, runs the query, hands results
back; llama writes the answer. Code's job: safe args, real data.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import store
from agent import llm
from agent.prompts import AGENT_SYSTEM, KIND_LABEL, TOOLS

_MAX_ROUNDS = 3      # tool-call rounds per user message
_MAX_ROWS = 20


def _embedded_calls(content: str) -> list[tuple[str, dict]]:
    """Model wrote tool calls as JSON text → [(name, args)].
    Accepts name/parameters, name/arguments, tool/tool_input
    shapes; only known tool names are promoted."""
    if not content:
        return []
    known = {t["function"]["name"] for t in TOOLS}
    calls, dec, i = [], json.JSONDecoder(), 0
    while True:
        j = content.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(content[j:])
        except json.JSONDecodeError:
            i = j + 1
            continue
        i = j + end
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("tool")
            args = next((obj[k] for k in
                         ("parameters", "arguments", "args",
                          "tool_input")
                         if isinstance(obj.get(k), dict)), None)
            if name in known and isinstance(args, dict):
                calls.append((name, args))
    return calls


def _rows(rows: list[dict]) -> list[dict]:
    """Compact view of a row for the model — no internals."""
    keep = ("title", "description", "area", "price", "contact",
            "bedrooms", "make", "model", "year", "mileage")
    return [{k: r[k] for k in keep if r.get(k)} for r in rows]


class SearchSession:
    """One search conversation — anonymous, keyed by a cookie."""

    def __init__(self):
        self.filters: dict = {"kind": None}
        self.last_results: list[dict] = []
        self.history: list[dict] = [
            {"role": "system", "content": AGENT_SYSTEM}]

    # ---------- tools (llama calls, code executes) ----------

    def _run_tool(self, name: str, args: dict) -> str:
        if name == "browse_catalogue":
            g = args.get("group")
            kinds = [k for k in store.KIND_TABLES
                     if not g or k.endswith(f"_{g}")] \
                if g in ("rent", "sell") else \
                list(store.KIND_TABLES)
            out = {}
            for k in kinds:
                rows = store.search(k, limit=10000)
                if rows:
                    out[KIND_LABEL[k]] = len(rows)
            self.last_results = []
            return json.dumps(out or {"note": "no listings yet"})

        if name == "search_listings":
            kind = args.get("kind")
            kinds = [kind] if kind in store.KIND_TABLES \
                else list(store.KIND_TABLES)
            try:
                lim = min(int(args.get("limit") or 10), _MAX_ROWS)
            except (TypeError, ValueError):
                lim = 10        # model passed junk like "omit"
            rows = []
            for k in kinds:
                rows += store.search(
                    k,
                    area=str(args.get("area") or ""),
                    bedrooms=str(args.get("bedrooms") or ""),
                    make=str(args.get("make") or ""),
                    model=str(args.get("model") or ""),
                    limit=lim)
            rows.sort(key=lambda r: r.get("created") or 0,
                      reverse=True)
            rows = rows[:lim]
            self.last_results = rows
            self.filters = {f: args.get(f) for f in
                            ("kind", "area", "bedrooms", "make",
                             "model") if args.get(f)}
            if not rows and args.get("area"):
                # area was the only blocker? Re-run WITHOUT it and
                # hand back real rows — a count alone invites the
                # model to invent listings it never saw
                rows = []
                for k in kinds:
                    rows += store.search(
                        k,
                        bedrooms=str(args.get("bedrooms") or ""),
                        make=str(args.get("make") or ""),
                        model=str(args.get("model") or ""),
                        limit=lim)
                rows.sort(key=lambda r: r.get("created") or 0,
                          reverse=True)
                rows = rows[:lim]
                if rows:
                    self.last_results = rows
                    return json.dumps(
                        {"note": "nothing in "
                                 f"'{args['area']}' — these are "
                                 "from other areas",
                         "results": _rows(rows)})
            if not rows:
                areas = sorted({r.get("area") for k in kinds
                                for r in store.search(
                                    k, limit=10000)
                                if r.get("area")})
                return json.dumps(
                    {"note": "nothing matched",
                     "available_areas": areas})
            return json.dumps(_rows(rows))

        return json.dumps({"error": f"unknown tool {name}"})

    # ---------- agent loop ----------

    def step(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        try:
            return self._loop()
        except Exception:
            return "Something glitched on my side — try that again?"

    def _loop(self) -> str:
        for _ in range(_MAX_ROUNDS):
            msg = llm.chat_full(self.history, tools=TOOLS)
            if not msg.get("tool_calls"):
                # 8B sometimes emits the call as JSON text —
                # promote it so the loop keeps turning
                emb = _embedded_calls(msg.get("content") or "")
                if emb:
                    msg = {"role": "assistant", "content": "",
                           "tool_calls": [
                               {"id": f"emb{i}",
                                "type": "function",
                                "function": {
                                    "name": n,
                                    "arguments": json.dumps(a)}}
                               for i, (n, a) in enumerate(emb)]}
            if not msg.get("tool_calls"):
                reply = (msg.get("content") or "").strip()
                if not reply:
                    reply = "Could you say that another way?"
                self.history.append(
                    {"role": "assistant", "content": reply})
                return reply
            self.history.append(msg)          # the call itself
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.history.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": self._run_tool(fn.get("name", ""),
                                              args)})
        # model kept calling tools past the round cap — answer anyway
        msg = llm.chat_full(self.history)
        reply = (msg.get("content") or "").strip() or \
            "I'm stuck — try asking differently?"
        self.history.append({"role": "assistant", "content": reply})
        return reply
