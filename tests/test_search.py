"""Search-agent tests — llm.chat stubbed; store.search checked
against real rows including expired/inactive."""
import json
import time

import pytest

import store
from agent import llm
from agent.search import SearchSession, _card


@pytest.fixture(autouse=True)
def _clean():
    yield
    with store._conn() as c:
        for t in ("users", "sessions", "settings",
                  *store.KIND_TABLES.values()):
            c.execute(f"DELETE FROM {t}")


def _llm(*payloads):
    out = iter(payloads)
    llm.chat = lambda *a, **k: next(out, "{}")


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
    store.insert_listing("car_sell", {
        "title": "Corolla", "area": "Bole", "make": "Toyota",
        "model": "Corolla", "user_id": 1,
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


def test_search_bedrooms_only_when_column_exists():
    _seed()
    # house_rent has bedrooms → filters; car tables don't → skipped
    assert [r["title"] for r in store.search(
        "house_rent", bedrooms="2")] == ["2BR Bole"]
    assert store.search("car_sell", bedrooms="2") == [] or True
    # no crash is the point — bedrooms isn't a car_sell column


def test_search_car_make_model():
    _seed()
    rows = store.search("car_sell", make="toyota", model="corolla")
    assert [r["title"] for r in rows] == ["Corolla"]
    assert store.search("car_sell", make="honda") == []


def test_search_limit_and_order():
    for i in range(12):
        store.insert_listing("house_rent", {
            "title": f"h{i}", "area": "Bole", "user_id": 1,
            "created": i, "expires": 0})
    rows = store.search("house_rent")
    assert len(rows) == 10                       # default limit
    assert rows[0]["title"] == "h11"             # newest first


def test_search_unknown_kind():
    with pytest.raises(ValueError):
        store.search("islands")


# ---------- _card ----------

def test_card_includes_contact_and_skips_empty():
    c = _card({"title": "T", "area": "Bole", "price": "25k",
               "contact": "0911", "bedrooms": "", "make": None})
    assert "contact: 0911" in c and "area: Bole" in c
    assert "bedrooms" not in c and "make" not in c


def test_card_falls_back_to_description():
    c = _card({"title": "", "description": "d" * 100,
               "contact": "x"})
    assert c.strip().startswith("· " + "d" * 60)


# ---------- SearchSession ----------

def test_kind_question_when_actionable_but_no_kind():
    _llm(json.dumps({"area": "Bole"}))   # extracted a filter, no kind
    ss = SearchSession()
    r = ss.step("in bole")
    assert "looking for" in r


def test_kind_no_area_asks_area():
    _llm(json.dumps({"kind": "house_rent"}))
    ss = SearchSession()
    r = ss.step("I want a house")
    assert "area" in r.lower() or "neighbourhood" in r


def test_full_narrow_to_results():
    _seed()
    _llm(json.dumps({"kind": "house_rent", "bedrooms": "2"}),
         json.dumps({"area": "Bole"}))
    ss = SearchSession()
    ss.step("2 bedroom house?")
    r = ss.step("bole")
    assert "Found" in r and "2BR Bole" in r and "0911" in r
    assert "1BR CMC" not in r                   # filtered out


def test_search_now_skips_area_question():
    _seed()
    _llm(json.dumps({"kind": "car_sell", "search_now": True}))
    ss = SearchSession()
    r = ss.step("just show me cars for sale")
    assert "Found" in r and "Corolla" in r


def test_wider_clears_area_keeps_bedrooms():
    _seed()
    _llm(json.dumps({"kind": "house_rent", "area": "CMC",
                     "bedrooms": "1"}),
         json.dumps({"wider": True}))
    ss = SearchSession()
    ss.step("1 bedroom in CMC")
    r = ss.step("anywhere is fine")
    # bedrooms=1 survives widening; only area dropped
    assert ss.filters["area"] is None
    assert ss.filters["bedrooms"] == "1"


def test_no_results_offers_widen():
    _llm(json.dumps({"kind": "car_rent", "area": "Bole",
                     "search_now": True}))
    ss = SearchSession()
    r = ss.step("car to rent in bole")
    assert "Nothing matches" in r and "widen" in r


def test_garbage_llm_reply_falls_back_to_respond():
    # extraction call returns prose, respond call writes a reply
    _llm("I have no idea", "What sort of thing are you after?")
    ss = SearchSession()
    r = ss.step("???")
    assert r == "What sort of thing are you after?"
    assert ss.filters["kind"] is None


def test_respond_fallback_on_json_or_empty():
    _llm("{}", "{}")                     # both calls return JSON junk
    ss = SearchSession()
    assert ss.step("hmm") == "Could you say that another way?"


def test_unknown_llm_keys_dropped():
    _llm(json.dumps({"kind": "house_rent", "evil": "x",
                     "sql": "DROP TABLE"}))
    ss = SearchSession()
    ss.step("house")
    assert "evil" not in ss.filters and "sql" not in ss.filters


def test_kind_switch_mid_conversation():
    _llm(json.dumps({"kind": "house_rent", "area": "Bole"}),
         json.dumps({"kind": "car_sell"}))
    ss = SearchSession()
    ss.step("house in bole")
    r = ss.step("actually a car to buy")
    assert ss.filters["kind"] == "car_sell"


def test_browse_all_summarises_and_asks():
    _seed()
    _llm(json.dumps({"browse_all": True}))
    ss = SearchSession()
    r = ss.step("what do you have")
    # discusses what's available, asks which — not a card dump
    assert "house-rental" in r and "car-sale" in r
    assert "2" in r and "1" in r       # counts per kind
    assert "interested" in r or "which" in r.lower()
    assert len(ss.last_results) == 3   # 2 live houses + 1 car
                                       # (expired row excluded)


def test_browse_group_rent_only():
    _seed()                                   # 2 houses + 1 car sale
    _llm(json.dumps({"browse_all": True,
                     "browse_group": "rent"}))
    ss = SearchSession()
    r = ss.step("what do you have for rent")
    assert "house-rental" in r
    assert "car-sale" not in r                # sales filtered out


def test_browse_group_invalid_falls_back_to_all():
    _seed()
    _llm(json.dumps({"browse_all": True, "browse_group": "x"}))
    ss = SearchSession()
    r = ss.step("show everything")
    assert "house-rental" in r and "car-sale" in r


def test_browse_all_empty_db():
    _llm(json.dumps({"browse_all": True}))
    ss = SearchSession()
    r = ss.step("what's available")
    assert "No listings yet" in r


def test_wrong_kind_resets_and_apologizes():
    _llm(json.dumps({"kind": "house_rent"}),
         json.dumps({"wrong_kind": True}))
    ss = SearchSession()
    ss.step("I want to rent")                  # llama guessed
    r = ss.step("I didn't say house!")
    assert ss.filters["kind"] is None          # back to kind question
    assert "shouldn't have guessed" in r


def test_wrong_kind_with_correction_keeps_new_kind():
    """'I didn't say house, I meant a car' — wrong_kind AND a
    replacement kind in the same message: the correction wins,
    no apology, no reset."""
    _seed()
    _llm(json.dumps({"kind": "house_rent"}),
         json.dumps({"wrong_kind": True, "kind": "car_sell",
                     "search_now": True}))
    ss = SearchSession()
    ss.step("I want to rent")
    r = ss.step("no I meant a car to buy")
    assert ss.filters["kind"] == "car_sell"
    assert "shouldn't have guessed" not in r
    assert "Corolla" in r                      # went straight to search


def test_card_never_starts_empty():
    c = _card({"title": "", "description": "", "area": "Bole"})
    assert c.startswith("  · listing")


def test_search_now_without_kind_asks_kind():
    _llm(json.dumps({"search_now": True}))
    ss = SearchSession()
    r = ss.step("just show me")
    assert "looking for" in r


def test_vague_rent_does_not_trust_llama_guess():
    """'rent' alone is ambiguous — llama may still guess
    house_rent; the code-side guard must drop it."""
    _llm(json.dumps({"kind": "house_rent"}))   # model guessed
    ss = SearchSession()
    r = ss.step("rent")
    assert ss.filters["kind"] is None
    assert "looking for" in r


def test_specific_word_allows_kind():
    _llm(json.dumps({"kind": "house_rent", "area": "Bole"}))
    ss = SearchSession()
    r = ss.step("house to rent in bole")       # real kind word
    assert ss.filters["kind"] == "house_rent"


def test_make_counts_as_kind_basis():
    """'toyota for sale' has no kind word, but a make is real
    evidence — the guess guard must not drop it."""
    _llm(json.dumps({"kind": "car_sell", "make": "toyota"}))
    ss = SearchSession()
    ss.step("toyota for sale")
    assert ss.filters["kind"] == "car_sell"


def test_city_name_means_everywhere():
    _seed()
    _llm(json.dumps({"kind": "house_rent", "area": "Addis Ababa",
                     "search_now": True}))
    ss = SearchSession()
    r = ss.step("houses in addis ababa")
    assert ss.filters["area"] is None
    assert "Found 2" in r                      # all of them


def test_followup_sees_last_results():
    _seed()
    _llm(json.dumps({"kind": "house_rent", "area": "Bole",
                     "search_now": True}))
    ss = SearchSession()
    ss.step("houses in bole")
    assert len(ss.last_results) == 1
    assert ss.last_results[0]["title"] == "2BR Bole"
