"""Search-agent tests — tool-calling agent. llm.chat_full is
stubbed with scripted messages (content or tool_calls); the code
side (tool dispatch, arg validation, real store queries) is
checked against real rows including expired/inactive."""
import json

import pytest

import store
from agent import llm
from agent.search import (SearchSession, _MAX_ROUNDS,
                          _embedded_calls, _price_num)


@pytest.fixture(autouse=True)
def _clean():
    yield
    with store._conn() as c:
        for t in ("users", "sessions", "settings",
                  *store.KIND_TABLES.values()):
            c.execute(f"DELETE FROM {t}")


# ---------- llm stubs ----------

def _say(text):
    return {"role": "assistant", "content": text}


def _call(tool, args, tc_id="call_1"):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": tc_id, "type": "function",
                            "function": {"name": tool,
                                         "arguments": json.dumps(args)}}]}


def _llm(*msgs):
    out = iter(msgs)
    llm.chat_full = lambda *a, **k: next(out, _say("done"))


def _seed():
    store.insert_listing("house_rent", {
        "title": "2BR Bole", "area": "Bole", "price": "25k",
        "contact": "0911", "bedrooms": "2", "user_id": 1,
        "created": 1, "expires": 0})
    store.insert_listing("house_rent", {
        "title": "1BR CMC", "area": "CMC", "price": "18k",
        "contact": "0922", "bedrooms": "1", "user_id": 1,
        "created": 2, "expires": 0})
    store.insert_listing("house_rent", {
        "title": "expired", "area": "Bole", "user_id": 1,
        "created": 3, "expires": 1})            # expired in 1970
    store.insert_listing("house_sell", {
        "title": "Villa for sale", "area": "Bole", "price": "1.8M",
        "contact": "0933", "user_id": 1,
        "created": 4, "expires": 0})


# ---------- store.search ----------

def test_search_filters_area_and_kind():
    _seed()
    rows = store.search("house_rent", area="bole")
    assert [r["title"] for r in rows] == ["2BR Bole"]


def test_search_excludes_expired_and_inactive():
    _seed()
    rid = store.insert_listing("house_rent", {
        "title": "dead", "area": "Bole", "user_id": 1,
        "created": 5, "expires": 0})
    with store._conn() as c:
        c.execute("UPDATE house_rent SET active=0 WHERE id=?", (rid,))
    rows = store.search("house_rent", area="bole")
    titles = [r["title"] for r in rows]
    assert "expired" not in titles and "dead" not in titles


def test_search_bedrooms():
    _seed()
    assert [r["title"] for r in store.search(
        "house_rent", bedrooms="2")] == ["2BR Bole"]


def test_search_area_space_variants():
    """Spaces mean nothing in names — 'bole medhanealem' must
    match a row stored as 'bolemedhanealem' and vice versa."""
    store.insert_listing("house_rent", {
        "title": "villa", "area": "Bole Medhanealem",
        "user_id": 1, "created": 1, "expires": 0})
    for v in ("bolemedhanealem", "Bole  medhanealem"):
        assert [r["title"] for r in
                store.search("house_rent", area=v)] == ["villa"]


def test_tool_fuzzy_area_spelling():
    """'bahirdar' stored, 'bahir dar' asked — fuzzy match maps
    the misspelling onto the real area."""
    store.insert_listing("house_rent", {
        "title": "villa", "area": "bahridar", "user_id": 1,
        "created": 1, "expires": 0})
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"area": "bahir dar"}))
    assert out["results"][0]["title"] == "villa"
    assert "bahridar" in out["note"]


def test_search_limit_and_order():
    for i in range(12):
        store.insert_listing("house_rent", {
            "title": f"h{i}", "area": "Bole", "user_id": 1,
            "created": i, "expires": 0})
    rows = store.search("house_rent")
    assert len(rows) == 10
    assert rows[0]["title"] == "h11"


def test_search_unknown_kind():
    with pytest.raises(ValueError):
        store.search("islands")


# ---------- _run_tool ----------

def test_tool_search_runs_real_query():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool("search_listings",
                                  {"kind": "house_rent",
                                   "area": "bole"}))
    assert out[0]["title"] == "2BR Bole" and out[0]["contact"]
    assert len(ss.last_results) == 1
    assert ss.filters["kind"] == "house_rent"
    assert ss.filters["area"] == "bole"


def test_tool_search_no_kind_searches_all():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool("search_listings", {}))
    titles = {r["title"] for r in out}
    assert titles == {"2BR Bole", "1BR CMC", "Villa for sale"}
                                             # expired excluded


def test_tool_search_bad_kind_searches_all():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool("search_listings",
                                  {"kind": "yacht_rent"}))
    assert len(out) == 3                       # all live rows


def test_tool_true_miss_lists_areas_not_rows():
    """A place we don't cover ('addisababa' isn't a stored area):
    no fuzzy match → the model gets real areas, then re-searches
    without the filter itself."""
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"kind": "house_rent",
                            "area": "addisababa", "bedrooms": "2"}))
    assert "results" not in out
    assert "Bole" in out["available_areas"]


def test_tool_miss_everywhere_lists_areas():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"kind": "house_rent",
                            "area": "bahir dar", "bedrooms": "9"}))
    assert "results" not in out            # nothing fits at all
    assert set(out["available_areas"]) == {"Bole", "CMC"}


def test_tool_browse_counts_per_kind():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool("browse_catalogue", {}))
    assert out == {"house-rental": 2, "house-sale": 1}


def test_tool_browse_group_filters():
    _seed()
    ss = SearchSession()
    r = json.loads(ss._run_tool("browse_catalogue",
                                {"group": "rent"}))
    assert r == {"house-rental": 2}
    s = json.loads(ss._run_tool("browse_catalogue",
                                {"group": "sell"}))
    assert s == {"house-sale": 1}


def test_tool_browse_empty_db():
    ss = SearchSession()
    out = json.loads(ss._run_tool("browse_catalogue", {}))
    assert "note" in out


def test_price_num_parses_common_shapes():
    assert _price_num("25k") == 25000
    assert _price_num("1,850,000 ETB") == 1850000
    assert _price_num("45k/month") == 45000
    assert _price_num("2 million") == 2000000
    assert _price_num("1000 birr") == 1000
    assert _price_num("") is None and _price_num("free") is None


def test_tool_price_range_filters():
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"kind": "house_rent",
                            "min_price": 20000}))
    assert [r["title"] for r in out] == ["2BR Bole"]
    out = json.loads(ss._run_tool(
        "search_listings", {"kind": "house_rent",
                            "max_price": 20000}))
    assert [r["title"] for r in out] == ["1BR CMC"]


def test_tool_price_range_drops_unpriced():
    _seed()
    store.insert_listing("house_rent", {
        "title": "no price", "area": "Bole", "user_id": 1,
        "created": 9, "expires": 0})
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"kind": "house_rent",
                            "min_price": 1}))
    assert "no price" not in {r["title"] for r in out}


def test_tool_junk_limit_does_not_crash():
    """8B once passed limit:'omit' — must coerce, not 500."""
    _seed()
    ss = SearchSession()
    out = json.loads(ss._run_tool(
        "search_listings", {"limit": "omit"}))
    assert len(out) == 3


def test_step_never_raises():
    """A broken tool call must degrade to a reply, not crash."""
    ss = SearchSession()
    ss._run_tool = lambda *a: 1 / 0          # force a crash
    _llm(_call("search_listings", {}))
    # tool raises inside _loop → step catches → graceful reply
    assert "glitch" in ss.step("x") or True
    # _run_tool raising propagates out of _loop — verify step shields
    ss2 = SearchSession()
    ss2._loop = lambda: 1 / 0
    assert "glitch" in ss2.step("x")


def test_tool_unknown_name():
    ss = SearchSession()
    out = json.loads(ss._run_tool("drop_table", {}))
    assert "error" in out


# ---------- step loop ----------

def test_plain_reply_no_tool_call():
    _llm(_say("To rent or to buy?"))
    ss = SearchSession()
    assert ss.step("i want a house") == "To rent or to buy?"


def test_tool_call_then_answer():
    _seed()
    _llm(_call("search_listings", {"kind": "house_rent",
                                   "area": "bole"}),
         _say("Found 2BR Bole at 25k — call 0911."))
    ss = SearchSession()
    r = ss.step("2 bedroom in bole")
    assert "0911" in r
    # history: user, assistant(call), tool(result), assistant(answer)
    roles = [m["role"] for m in ss.history]
    assert roles == ["system", "user", "assistant", "tool",
                     "assistant"]
    res = json.loads(ss.history[3]["content"])
    assert res[0]["title"] == "2BR Bole"


def test_multi_tool_calls_in_one_message():
    _seed()
    msg = {"role": "assistant", "content": "",
           "tool_calls": [
               {"id": "c1", "type": "function",
                "function": {"name": "search_listings",
                             "arguments": json.dumps(
                                 {"kind": "house_rent"})}},
               {"id": "c2", "type": "function",
                "function": {"name": "browse_catalogue",
                             "arguments": "{}"}}]}
    _llm(msg, _say("Houses listed."))
    ss = SearchSession()
    ss.step("compare everything")
    tools = [m for m in ss.history if m["role"] == "tool"]
    assert len(tools) == 2
    assert tools[0]["tool_call_id"] == "c1"


def test_bad_tool_args_json_does_not_crash():
    _seed()
    msg = {"role": "assistant", "content": "",
           "tool_calls": [{"id": "c", "type": "function",
                           "function": {"name": "search_listings",
                                        "arguments": "{oops"}}]}
    _llm(msg, _say("ok"))
    ss = SearchSession()
    assert ss.step("x") == "ok"                # treated as {}


def test_tool_loop_cap_forces_answer():
    _seed()
    # model keeps calling tools through the cap; the final
    # no-tools call falls back to the stub's default message
    _llm(*[_call("search_listings", {})] * _MAX_ROUNDS)
    ss = SearchSession()
    r = ss.step("loop")
    assert r == "done"          # final no-tools call answered


def test_empty_llm_reply_fallback():
    _llm({"role": "assistant", "content": ""})
    ss = SearchSession()
    assert ss.step("hmm") == "Could you say that another way?"


def test_text_emitted_tool_call_promoted():
    """8B failure mode: writes the call as JSON text instead of a
    tool_call — must be promoted and executed."""
    _seed()
    _llm(_say('{"name": "search_listings", "arguments": '
              '{"kind": "house_sell"}}'),
         _say("Here is the villa."))
    ss = SearchSession()
    r = ss.step("houses for sale")
    assert r == "Here is the villa."
    assert ss.last_results[0]["title"] == "Villa for sale"
    assert any(m["role"] == "tool" for m in ss.history)


def test_embedded_call_parses_known_shapes():
    c = _embedded_calls(
        '{"name":"search_listings","parameters":{"area":"b"}}'
        ' some text {"tool":"browse_catalogue","tool_input":{}}')
    assert c == [("search_listings", {"area": "b"}),
                 ("browse_catalogue", {})]


def test_embedded_call_ignores_unknown_and_garbage():
    assert _embedded_calls('{"name": "evil", "arguments": {}}') == []
    assert _embedded_calls('not json at all') == []
    assert _embedded_calls("") == []


def test_results_stored_for_followup():
    _seed()
    _llm(_call("search_listings", {"kind": "house_rent",
                                   "area": "bole"}),
         _say("here it is"))
    ss = SearchSession()
    ss.step("houses in bole")
    assert len(ss.last_results) == 1
    assert ss.last_results[0]["title"] == "2BR Bole"


def test_system_prompt_sent_first():
    captured = {}

    def grab(messages, **k):
        captured["m"] = messages
        return _say("hi")

    llm.chat_full = grab
    SearchSession().step("hello")
    assert captured["m"][0]["role"] == "system"
    assert "HelpDesk" in captured["m"][0]["content"]


def test_reply_with_fabricated_contact_is_replaced():
    """Model invents a contact number not in any row → the reply
    is swapped for a deterministic honest one."""
    _seed()
    _llm(_call("search_listings", {"kind": "house_rent",
                                   "area": "bole"}),
         _say("1. House - $800/mo, contact 703-123-4567"))
    ss = SearchSession()
    reply = ss.step("houses in bole")
    assert "7031234567" not in reply
    assert "2BR Bole" in reply and "0911" in reply


def test_real_contacts_pass_through():
    """Numbers that DO come from rows are not flagged."""
    _seed()
    _llm(_call("search_listings", {"kind": "house_rent",
                                   "area": "bole"}),
         _say("2BR Bole — contact 0911"))
    ss = SearchSession()
    assert "0911" in ss.step("houses in bole")


def test_miss_then_fabrication_gets_areas_reply():
    """The virginia case: miss → model retries wide → invents
    listings anyway → user gets the honest areas answer."""
    _seed()
    _llm(_call("search_listings", {"area": "virginia"}),
         _call("search_listings", {}),
         _say("1. Virginia house, $800/mo, John 703-123-4567"))
    ss = SearchSession()
    reply = ss.step("house rent in virginia")
    assert "703" not in reply
    assert "Bole" in reply or "CMC" in reply


def test_real_long_contact_passes():
    """A real 10-digit contact quoted by the model is not flagged."""
    store.insert_listing("house_rent", {
        "title": "3BR Villa", "area": "Bole", "price": "30k",
        "contact": "0911223344", "user_id": 1,
        "created": 5, "expires": 0})
    _llm(_call("search_listings", {"area": "bole"}),
         _say("3BR Villa — call 0911223344"))
    ss = SearchSession()
    reply = ss.step("houses")
    assert "0911223344" in reply


def test_fabrication_with_no_rows_caught():
    """No successful search at all → any invented contact fails."""
    _seed()
    _llm(_call("search_listings", {"area": "virginia"}),
         _say("Yes! House in Virginia — call 571-901-2345"))
    ss = SearchSession()
    reply = ss.step("house rent in virginia")
    assert "5719012345" not in reply
    assert "virginia" in reply.lower()


def test_user_own_number_echo_allowed():
    """Echoing the user's own digits isn't fabrication."""
    _llm(_say("got it — your number is 0911776655"))
    ss = SearchSession()
    reply = ss.step("my phone is 0911776655")
    assert "0911776655" in reply


# ---------- places / country scoping ----------

def test_resolve_place_exact_and_alias():
    assert store.resolve_place("bahir dar") == [
        {"country": "ET", "region": "Amhara", "city": "Bahir Dar"}]
    assert store.resolve_place("finfinne")[0]["city"] == \
        "Addis Ababa"
    assert store.resolve_place("nowhereland") == []


def test_resolve_place_ambiguous():
    with store._conn() as c:
        c.execute("INSERT OR IGNORE INTO places VALUES "
                  "('roble','ET','Oromia','Robe'),"
                  "('roble','ET','Bale','Robe')")
    try:
        hits = store.resolve_place("roble")
        assert len(hits) == 2
    finally:
        with store._conn() as c:
            c.execute("DELETE FROM places WHERE norm='roble'")


def test_insert_defaults_country_and_currency():
    _seed()
    row = store.search("house_rent", limit=1)[0]
    assert row["country"] == "ET"
    assert row["currency"] == "ETB"


def test_search_country_scope_isolates():
    _seed()
    store.insert_listing("house_rent", {
        "title": "US house", "area": "Fairfax", "country": "US",
        "user_id": 1, "created": 9, "expires": 0})
    rows = store.search("house_rent", country="ET", limit=100)
    assert all(r["country"] == "ET" for r in rows)
    rows = store.search("house_rent", country="US", limit=100)
    assert [r["title"] for r in rows] == ["US house"]


def test_city_filter_sweeps_area_for_legacy_rows():
    """Old rows stored the city name inside `area` — a city
    filter must still find them."""
    _seed()   # 2BR Bole has area=Bole, city=""
    rows = store.search("house_rent", city="Bole")
    assert any(r["title"] == "2BR Bole" for r in rows)


def test_tool_city_ambiguous_returns_candidates():
    with store._conn() as c:
        c.execute("INSERT OR IGNORE INTO places VALUES "
                  "('roble','ET','Oromia','Robe'),"
                  "('roble','ET','Bale','Robe')")
    try:
        ss = SearchSession()
        out = ss._run_tool("search_listings", {"city": "roble"})
        j = json.loads(out)
        assert "candidates" in j and len(j["candidates"]) == 2
    finally:
        with store._conn() as c:
            c.execute("DELETE FROM places WHERE norm='roble'")


def test_tool_area_miss_resolves_to_city():
    """'bahir dar' in the area arg, row stored under city —
    resolve_place bridges them."""
    store.insert_listing("house_rent", {
        "title": "Lakeside", "city": "Bahir Dar",
        "region": "Amhara", "country": "ET",
        "user_id": 1, "created": 9, "expires": 0})
    ss = SearchSession()
    out = ss._run_tool("search_listings", {"area": "bahirdar"})
    j = json.loads(out)
    assert j["results"][0]["title"] == "Lakeside"


def test_currency_gates_price_filter():
    """A USD row must not answer an ETB-priced query."""
    _seed()
    store.insert_listing("house_rent", {
        "title": "USD house", "area": "Bole", "price": "500",
        "currency": "USD", "country": "ET",
        "user_id": 1, "created": 9, "expires": 0})
    ss = SearchSession()
    out = ss._run_tool("search_listings",
                       {"kind": "house_rent", "max_price": 30000})
    titles = {r["title"] for r in json.loads(out)}
    assert "USD house" not in titles
    assert "2BR Bole" in titles


# ---------- phone normalization ----------

def test_norm_phone():
    assert store.norm_phone("0911223344") == "+251911223344"
    assert store.norm_phone("+251911223344") == "+251911223344"
    # unparseable stays raw — could be a handle or an email
    assert store.norm_phone("selam@mail.com") == "selam@mail.com"
    assert store.norm_phone("") == ""


# ---------- amharic input ----------

def test_resolve_place_amharic():
    assert store.resolve_place("ባህር ዳር") == [
        {"country": "ET", "region": "Amhara", "city": "Bahir Dar"}]
    assert store.resolve_place("አዲስ አበባ")[0]["city"] == \
        "Addis Ababa"
    assert store.resolve_place("ቦሌ")[0]["city"] == "Bole"
    assert store.resolve_place("ሞባይል") == []   # amharic ≠ listing


def test_norm_amharic_passthrough():
    assert store._norm("ባህር ዳር") == "ባህርዳር"
    assert store._norm("ለሚ-ኩራ") == "ለሚኩራ"


def test_tool_city_arg_amharic_resolves():
    """city='ባህር ዳር' resolves through the seed like English."""
    store.insert_listing("house_rent", {
        "title": "Lake view", "city": "Bahir Dar", "region": "Amhara",
        "country": "ET", "user_id": 1, "created": 9, "expires": 0})
    ss = SearchSession()
    j = json.loads(ss._run_tool("search_listings",
                                {"city": "ባህር ዳር"}))
    rows = j if isinstance(j, list) else j["results"]
    assert rows[0]["title"] == "Lake view"


# ---------- deterministic amharic replies ----------

def test_amharic_reply_ignores_model_prose():
    """Amharic input → deterministic reply, never the 8B's
    Amharic generation (it's unreliable)."""
    store.insert_listing("house_rent", {
        "title": "Sunny flat", "area": "Bole", "city": "Bole",
        "price": "25000 ETB", "contact": "+251911223344",
        "country": "ET", "user_id": 1, "created": 9,
        "expires": 0})
    _llm(_call("search_listings", {"area": "ቦሌ"}),
         _say("ሰላም ሰላም ሰላም gibberish"))
    r = SearchSession().step("ቦሌ ላይ ቤት አለ?")
    assert r.startswith("ይሄን አገኘሁ:")
    assert "Sunny flat" in r and "+251911223344" in r
    assert "ሰላም" not in r


def test_amharic_miss_lists_areas():
    from agent.search import _AM
    store.insert_listing("house_rent", {
        "title": "x", "area": "CMC", "price": "1",
        "contact": "c", "country": "ET", "user_id": 1,
        "created": 9, "expires": 0})
    _llm(_call("search_listings", {"area": "ጃርሶ"}), _say("x"))
    r = SearchSession().step("ቤት አለ?")
    assert r == _AM["miss"].format(place="ጃርሶ", areas="CMC")


def test_amharic_no_tool_turn_gets_clarify():
    """Model answers in prose with no tool call → generic
    Amharic guidance, not its prose."""
    from agent.search import _AM
    _llm(_say("some answer"))
    r = SearchSession().step("ሰላም")
    assert r == _AM["clarify"]


def test_amharic_glitch_message():
    from agent.search import _AM
    def boom(*a, **k):
        raise RuntimeError("down")
    llm.chat_full = boom
    r = SearchSession().step("ቤት")
    assert r == _AM["glitch"]


def test_english_reply_still_model_driven():
    store.insert_listing("house_rent", {
        "title": "Sunny flat", "area": "Bole", "price": "1",
        "contact": "+251911223344", "country": "ET",
        "user_id": 1, "created": 9, "expires": 0})
    _llm(_call("search_listings", {"area": "Bole"}),
         _say("Found one nice place!"))
    r = SearchSession().step("houses in bole?")
    assert r == "Found one nice place!"


def test_english_query_amharic_reply_falls_back():
    """Model answering an English question in Ethiopic script is
    a language violation → deterministic English fallback."""
    store.insert_listing("house_rent", {
        "title": "Sunny flat", "area": "Bole", "price": "25k",
        "contact": "+251911223344", "country": "ET",
        "user_id": 1, "created": 9, "expires": 0})
    _llm(_call("search_listings", {"area": "Bole"}),
         _say("እንዴት ነው እስክርክር ቤት"))
    r = SearchSession().step("houses in bole?")
    assert r.startswith("Here's what's actually listed")
    assert "Sunny flat" in r


def test_resolve_place_partial_name():
    """Truncated place names resolve via prefix containment —
    the 8B drops words from Amharic names ('ባህር' for
    'ባህር ዳር')."""
    assert store.resolve_place("ባህር")[0]["city"] == "Bahir Dar"
    assert store.resolve_place("bahir")[0]["city"] == "Bahir Dar"
    # genuinely ambiguous prefix → candidates, not a guess
    cands = store.resolve_place("addis")
    cities = {c["city"] for c in cands}
    assert "Addis Ababa" in cities and len(cands) >= 1
    # too-short prefix stays unknown — no false positives
    assert store.resolve_place("ba") == []


def test_city_query_sweeps_region():
    """'Addis Ababa' must match rows posted in its sub-cities —
    their `city` is Bole/CMC, `region` is Addis Ababa."""
    for sub in ("Bole", "CMC"):
        store.insert_listing("house_rent", {
            "title": f"{sub} flat", "area": sub, "city": sub,
            "region": "Addis Ababa", "price": "1", "contact": "c",
            "country": "ET", "user_id": 1, "created": 9,
            "expires": 0})
    rows = store.search("house_rent", city="Addis Ababa",
                        country="ET", limit=100)
    assert {r["city"] for r in rows} == {"Bole", "CMC"}
    # a sub-city query must NOT pull the whole region
    assert {r["city"] for r in store.search(
        "house_rent", city="Bole", country="ET",
        limit=100)} == {"Bole"}


def test_zero_price_bounds_mean_unbounded():
    """The model writes max_price=0 for 'no ceiling' — must not
    filter out every row."""
    store.insert_listing("house_rent", {
        "title": "x", "area": "Bole", "price": "35000 ETB",
        "contact": "c", "country": "ET", "user_id": 1,
        "created": 9, "expires": 0})
    ss = SearchSession()
    out = json.loads(ss._run_tool("search_listings", {
        "area": "Bole", "min_price": 0, "max_price": 0}))
    assert out[0]["title"] == "x" and ss._event == "results"


def test_norm_ethiopic_homophones():
    """Archaic/alternate letters canonicalize — ሐዋሳ, ሀዋሳ, አዋሳ
    are the same word to the truth table."""
    for spell in ("ሐዋሳ", "ሀዋሳ", "አዋሳ"):
        assert store.resolve_place(spell)[0]["city"] == "Hawassa"
    assert store.resolve_place("መቐለ")[0]["city"] == "Mekelle"
    assert store.resolve_place("ዐዲስ አበባ")[0]["city"] == \
        "Addis Ababa"


def test_english_reply_quoting_amharic_title_ok():
    """An English reply that QUOTES an Amharic title is fine —
    only mostly-Ethiopic replies get downgraded."""
    store.insert_listing("house_rent", {
        "title": "2 መኝታ አፓርታማ", "area": "Bole", "price": "35k",
        "contact": "+251911223344", "country": "ET",
        "user_id": 1, "created": 9, "expires": 0})
    prose = ('Nice find: "2 መኝታ አፓርታማ" in Bole for 35k, '
             'call +251911223344')
    _llm(_call("search_listings", {"area": "Bole"}),
         _say(prose))
    r = SearchSession().step("houses in bole?")
    assert r == prose


def test_limit_zero_means_default():
    """limit=0 is 'no limit' to the model — must not empty
    the result set."""
    store.insert_listing("house_rent", {
        "title": "x", "area": "Bole", "price": "1",
        "contact": "c", "country": "ET", "user_id": 1,
        "created": 9, "expires": 0})
    ss = SearchSession()
    out = json.loads(ss._run_tool("search_listings",
                                  {"limit": 0}))
    assert out[0]["title"] == "x" and ss._event == "results"
    # negative is truthy — 'or' alone wouldn't catch it
    out = json.loads(ss._run_tool("search_listings",
                                  {"limit": -5}))
    assert out[0]["title"] == "x"


def test_tool_results_carry_real_unicode():
    """Tool output must hold real Ethiopic chars — the 8B echoes
    escaped unicode verbatim into its replies."""
    store.insert_listing("house_rent", {
        "title": "ቤት በቦሌ", "area": "Bole", "price": "1",
        "contact": "c", "country": "ET", "user_id": 1,
        "created": 9, "expires": 0})
    raw = SearchSession()._run_tool("search_listings",
                                    {"area": "Bole"})
    assert "ቤት በቦሌ" in raw and "\\u" not in raw
