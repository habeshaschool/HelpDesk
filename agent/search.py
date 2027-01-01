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

# Amharic gets deterministic replies, not model prose — the 8B's
# Amharic generation is unreliable, so its job stops at tool calls
_AM = {
    "found": "ይሄን አገኘሁ:",
    "miss": "በ{place} አላገኘሁም — ግን በ : {areas}። አለልዎት።",
    "which": "የትኛው ነው — {cands}?",
    "clarify": "ይቅርታ — ሌላ መንገድ ሞክር? ለምሳሌ "
               "'2 መኝታ ቤት በቦሌ'",
    "empty": "ምንም አልተገኘም።",
    "glitch": "ችግር አጋጥሞኛል — እንደገና ሞክር?",
    "none_yet": "እስካሁን ምንም የለም",
    "kind_rent": "የሚከራይ ቤት",
    "kind_sell": "የሚሸጥ ቤት",
}
_AM_KIND = {"house_rent": _AM["kind_rent"],
            "house_sell": _AM["kind_sell"]}


def _amharic(text: str) -> bool:
    return bool(re.search(r"[ሀ-፟]", text or ""))


def _mostly_amharic(text: str) -> bool:
    """Reply written mostly in Ethiopic — a wrong-language answer
    to an English question. A reply merely QUOTING an Amharic
    title (mostly latin) is fine and passes through."""
    am = len(re.findall(r"[ሀ-፟]", text or ""))
    en = len(re.findall(r"[a-zA-Z]", text or ""))
    return am > en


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
        self._lang = "en"          # reply language, per message
        self._event = None         # what the tools did this turn
        self._cands: list = []     # ambiguous-place candidates
        self._catalogue: dict = {} # browse_catalogue counts
        self._post_kind = None     # kind arg on start_posting
        self.history: list[dict] = [
            {"role": "system", "content": AGENT_SYSTEM}]

    # ---------- tools (llama calls, code executes) ----------

    def _run_tool(self, name: str, args: dict) -> str:
        print(f"[tool] {name} " +
              json.dumps(args, ensure_ascii=True), flush=True)
        if name == "start_posting":
            # intent flag — the caller (bot/web) owns routing;
            # the tool result just stops the model rambling
            self._event = "post_intent"
            self._post_kind = args.get("kind")
            return json.dumps({"note": "handing off to posting"})

        if name == "browse_catalogue":
            g = args.get("group")
            kinds = [k for k in store.KIND_TABLES
                     if not g or k.endswith(f"_{g}")] \
                if g in ("rent", "sell") else \
                list(store.KIND_TABLES)
            out = {}
            self._catalogue = {}
            for k in kinds:
                rows = store.search(k, country=config.COUNTRY,
                                    limit=10000)
                if rows:
                    out[KIND_LABEL[k]] = len(rows)
                    self._catalogue[k] = len(rows)
            self.last_results = []
            self._event = "catalog"
            return json.dumps(out or {"note": "no listings yet"},
                              ensure_ascii=False)

        if name == "search_listings":
            kind = args.get("kind")
            kinds = [kind] if kind in store.KIND_TABLES \
                else list(store.KIND_TABLES)
            try:
                # limit<=0 means "no limit" to the model —
                # same convention as max_price — default to 10
                lim = int(args.get("limit") or 10)
                lim = min(lim, _MAX_ROWS) if lim > 0 else 10
            except (TypeError, ValueError):
                lim = 10        # model passed junk like "omit"
            lo, hi = _num(args.get("min_price")), \
                     _num(args.get("max_price"))
            # the model writes 0 for "no bound" — never a real
            # constraint; treat non-positive as unbounded
            if lo is not None and lo <= 0:
                lo = None
            if hi is not None and hi <= 0:
                hi = None

            def candidates(cands: list[dict]) -> str:
                self._event = "cands"
                self._cands = [f"{c['city']}, {c['region']}, "
                               f"{c['country']}" for c in cands]
                return json.dumps(
                    {"note": "ambiguous place — ask the user "
                             "which one, don't guess",
                     "candidates": self._cands},
                    ensure_ascii=False)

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
                        self._event = "results"
                        return json.dumps(
                            {"note": f"'{args['area']}' matched "
                                     f"area '{norm[close[0]]}'",
                             "results": _rows(rows)},
                            ensure_ascii=False)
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
                        self._event = "results"
                        return json.dumps(
                            {"note": f"'{args['area']}' matched "
                                     f"city '{cands[0]['city']}, "
                                     f"{cands[0]['region']}'",
                             "results": _rows(rows)},
                            ensure_ascii=False)
            if not rows:
                areas = sorted({r.get("area") for k in kinds
                                for r in store.search(
                                    k, country=country,
                                    limit=10000)
                                if r.get("area")})
                self._missed = str(args.get("area") or "")
                self._areas = areas
                self._event = "miss"
                return json.dumps(
                    {"note": f"no listings in '{self._missed or
                              'that area'}' — listings exist ONLY "
                             "in the areas listed below; say that "
                             "plainly and offer to show them",
                     "available_areas": areas}, ensure_ascii=False)
            self._event = "results"
            # real unicode in tool results — the model echoes
            # \uXXXX escapes verbatim to users
            return json.dumps(_rows(rows), ensure_ascii=False)

        return json.dumps({"error": f"unknown tool {name}"})

    # ---------- honesty ----------

    @staticmethod
    def _nums(s: str) -> set[str]:
        """Phone-style numbers in a string, separators normalized
        away: '+251 911-223344' → '251911223344'. Commas are
        pre-stripped (they delimit numbers), but letters/prose
        always break a run — '35k, call +2519...' can never
        merge into a fake mega-number."""
        s = (s or "").replace(",", "")
        return {re.sub(r"\D", "", m) for m in
                re.findall(r"[+\d][\d\s().\-]*\d", s)}

    def _real_reply(self, reply: str) -> bool:
        """Every phone-length number the model says must come from
        a real source — a returned row or the user's own message
        (echoing their number is fine). The 8B sometimes invents
        whole listings, contacts included. Short numbers (years,
        prices) pass under the 7-digit bar."""
        src = [str(v) for r in self.last_results
               for v in r.values()]
        src += [m.get("content") or "" for m in self.history
                if m.get("role") == "user"]
        known = {n for s in src for n in self._nums(s)
                 if len(n) >= 7}
        return all(len(n) < 7 or n in known
                   for n in self._nums(reply))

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

    def _am_reply(self) -> str:
        """Deterministic Amharic reply from this turn's tool
        outcome — the model's own prose is never shown."""
        if self._event == "cands" and self._cands:
            return _AM["which"].format(
                cands=" ወይስ ".join(self._cands))
        if self._event == "miss":
            areas = ", ".join(self._areas) or _AM["none_yet"]
            return _AM["miss"].format(
                place=self._missed or "እዚያ", areas=areas)
        if self._event == "catalog":
            if not self._catalogue:
                return _AM["empty"]
            lines = [f"- {_AM_KIND.get(k, k)}: {n}"
                     for k, n in self._catalogue.items()]
            return "\n".join(lines)
        if self._event == "results" and self.last_results:
            lines = [f"- {r.get('title') or 'ቤት'} — "
                     f"{r.get('area') or r.get('city') or '-'}, "
                     f"{r.get('price') or '-'}, "
                     f"ስልክ {r.get('contact') or '-'}"
                     for r in self.last_results[:10]]
            return _AM["found"] + "\n" + "\n".join(lines)
        return _AM["clarify"]

    def _finish(self, reply: str) -> str:
        if self._lang == "am":
            reply = self._am_reply()
        elif _mostly_amharic(reply) or not self._real_reply(reply):
            # wrong-language or fabricated prose → deterministic
            reply = self._fallback_reply()
        self.history.append({"role": "assistant",
                             "content": reply})
        return reply

    # ---------- agent loop ----------

    def step(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        self._missed, self._areas = "", []
        self._event, self._cands, self._catalogue = None, [], {}
        self._post_kind = None
        self._lang = "am" if _amharic(text) else "en"
        try:
            return self._loop()
        except Exception:
            import traceback
            traceback.print_exc()
            return _AM["glitch"] if self._lang == "am" else \
                "Something glitched on my side — try that again?"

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
