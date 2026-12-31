"""Ask agent — open to anyone, no login. A real tool-calling
agent: llama reads the conversation and CALLS tools (search,
browse); code validates the args, runs the query, hands results
back; llama writes the answer. Code's job: safe args, real data.
"""
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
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


def _price_num(s: str) -> float | None:
    """'25k' → 25000, '1,850,000 ETB' → 1850000, '45k/mo' → 45000.
    None when there's no number to compare."""
    m = re.search(r"[\d,]+(?:\.\d+)?", s or "")
    if not m:
        return None
    n = float(m.group().replace(",", ""))
    if re.search(r"\d\s*mil", s, re.I):
        n *= 1_000_000
    elif re.search(r"\d\s*k\b", s, re.I):
        n *= 1_000
    return n


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _rows(rows: list[dict]) -> list[dict]:
    """Compact view of a row for the model — no internals."""
    keep = ("title", "description", "area", "city", "region",
            "country", "price", "currency", "contact",
            "bedrooms")
    return [{k: r[k] for k in keep if r.get(k)} for r in rows]


class SearchSession:
    """One search conversation — anonymous, keyed by a cookie."""

    def __init__(self):
        self.filters: dict = {"kind": None}
        self.last_results: list[dict] = []
        self._missed = ""          # area that matched nothing
        self._areas: list = []     # areas that do have listings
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
                rows = store.search(k, country=config.COUNTRY,
                                    limit=10000)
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
            lo, hi = _num(args.get("min_price")), \
                     _num(args.get("max_price"))

            def candidates(cands: list[dict]) -> str:
                return json.dumps(
                    {"note": "ambiguous place — ask the user "
                             "which one, don't guess",
                     "candidates": [
                         f"{c['city']}, {c['region']}, "
                         f"{c['country']}" for c in cands]})

            # an explicit city resolves against the truth table:
            # >1 = ambiguous (ask), 1 = canonical, 0 = literal
            city = str(args.get("city") or "")
            if city:
                cands = store.resolve_place(city)
                if len(cands) > 1:
                    return candidates(cands)
                if cands:
                    city = cands[0]["city"]
            country = str(args.get("country")
                          or config.COUNTRY)
            qcur = str(args.get("currency")
                       or config.CURRENCY).upper()

            def query(area: str, cap: int,
                      town: str = "") -> list[dict]:
                rows = []
                for k in kinds:
                    rows += store.search(
                        k, area=area, city=town or city,
                        bedrooms=str(args.get("bedrooms") or ""),
                        country=country, limit=cap)
                rows.sort(key=lambda r: r.get("created") or 0,
                          reverse=True)
                return rows

            def price_ok(r: dict) -> bool:
                if lo is None and hi is None:
                    return True
                # never compare across currencies — a row priced
                # in another currency drops out of a priced query
                if (r.get("currency") or qcur).upper() != qcur:
                    return False
                n = _price_num(r.get("price") or "")
                if n is None:
                    return False   # can't compare what isn't a number
                return (lo is None or n >= lo) and \
                       (hi is None or n <= hi)

            # fetch wide when price filters apply — the cap must
            # cut AFTER the price filter, not before
            wide = 10000 if (lo is not None or hi is not None) \
                else lim
            rows = [r for r in
                    query(str(args.get("area") or ""), wide)
                    if price_ok(r)][:lim]
            self.last_results = rows
            self.filters = {f: args.get(f) for f in
                            ("kind", "area", "city", "country",
                             "bedrooms", "min_price", "max_price",
                             "currency")
                            if args.get(f)}
            if not rows and args.get("area"):
                # misspelt variant of a real area? fuzzy-match the
                # request against the distinct areas we store
                norm = {r["area"].lower().replace(" ", ""):
                        r["area"] for k in kinds
                        for r in store.search(
                            k, country=country, limit=10000)
                        if r.get("area")}
                close = difflib.get_close_matches(
                    str(args["area"]).lower().replace(" ", ""),
                    norm, n=1, cutoff=0.7)
                if close:
                    rows = [r for r in query(norm[close[0]], wide)
                            if price_ok(r)][:lim]
                    if rows:
                        self.last_results = rows
                        return json.dumps(
                            {"note": f"'{args['area']}' matched "
                                     f"area '{norm[close[0]]}'",
                             "results": _rows(rows)})
            if not rows and args.get("area"):
                # real place name we just don't have listings in?
                # check the truth table — maybe it's a city
                cands = store.resolve_place(str(args["area"]))
                if len(cands) > 1:
                    return candidates(cands)
                if cands:
                    rows = [r for r in
                            query("", wide,
                                  town=cands[0]["city"])
                            if price_ok(r)][:lim]
                    if rows:
                        self.last_results = rows
                        return json.dumps(
                            {"note": f"'{args['area']}' matched "
                                     f"city '{cands[0]['city']}, "
                                     f"{cands[0]['region']}'",
                             "results": _rows(rows)})
            if not rows:
                areas = sorted({r.get("area") for k in kinds
                                for r in store.search(
                                    k, country=country,
                                    limit=10000)
                                if r.get("area")})
                self._missed = str(args.get("area") or "")
                self._areas = areas
                return json.dumps(
                    {"note": f"no listings in '{self._missed or
                              'that area'}' — listings exist ONLY "
                             "in the areas listed below; say that "
                             "plainly and offer to show them",
                     "available_areas": areas})
            return json.dumps(_rows(rows))

        return json.dumps({"error": f"unknown tool {name}"})

    # ---------- honesty ----------

    def _real_reply(self, reply: str) -> bool:
        """Every phone-length number the model says must come from
        a real source — a returned row or the user's own message
        (echoing their number is fine). The 8B sometimes invents
        whole listings, contacts included. Short numbers (years,
        prices) pass under the 7-digit bar."""
        digits = lambda s: re.findall(r"\d{7,}",
                                      re.sub(r"[^\d]", "", s))
        src = [str(v) for r in self.last_results
               for v in r.values()]
        src += [m.get("content") or "" for m in self.history
                if m.get("role") == "user"]
        known = {n for s in src for n in digits(s)}
        return all(n in known for n in digits(reply))

    def _fallback_reply(self) -> str:
        """Deterministic answer when the model fabricated data —
        honest beats fluent."""
        if self._missed:
            areas = ", ".join(self._areas) or "none yet"
            return (f"Nothing listed in {self._missed} — we only "
                    f"have listings in: {areas}. Want to see them?")
        if self.last_results:
            lines = [f"- {r.get('title') or 'listing'} — "
                     f"{r.get('area') or 'area n/a'}, "
                     f"{r.get('price') or 'price n/a'}, "
                     f"contact {r.get('contact') or 'n/a'}"
                     for r in self.last_results[:10]]
            return "Here's what's actually listed:\n" + \
                "\n".join(lines)
        return "Nothing matched that search."

    def _finish(self, reply: str) -> str:
        reply = reply if self._real_reply(reply) \
            else self._fallback_reply()
        self.history.append({"role": "assistant",
                             "content": reply})
        return reply

    # ---------- agent loop ----------

    def step(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        self._missed, self._areas = "", []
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
                return self._finish(reply)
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
        return self._finish(reply)
