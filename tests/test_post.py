"""Posting-agent tests — llm.chat is stubbed, so no model is hit.
Each test feeds scripted JSON extractions through the state machine.
"""
import json
import time

import pytest

import store
from agent import llm
from agent.post import PostSession, _extract_json


@pytest.fixture(autouse=True)
def _clean():
    yield
    with store._conn() as c:
        for t in ("users", "sessions", "settings",
                  *store.KIND_TABLES.values()):
            c.execute(f"DELETE FROM {t}")


@pytest.fixture
def user():
    uid = store.create_user(phone="0911", password="pw")
    return store.user_for(store.issue_session(uid))


def _llm(*payloads):
    """Scripted llm.chat — pops one JSON reply per call."""
    out = iter(payloads)
    llm.chat = lambda *a, **k: next(out, "{}")


# ---------- _extract_json ----------

def test_extract_json_plain_prose_and_garbage():
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json('sure! {"a": 1} done') == {"a": 1}
    assert _extract_json("no json here") == {}
    assert _extract_json("{broken") == {}
    assert _extract_json("") == {}


def test_unknown_llm_keys_dropped(user):
    _llm(json.dumps({"area": "Bole", "evil_key": "x",
                     "__proto__": 1}))
    ps = PostSession("house_rent", user)
    ps.step("house in bole")
    assert "evil_key" not in ps.fields
    assert "area" in ps.fields


# ---------- collect stage ----------

def test_asks_first_missing_field(user):
    _llm("{}")                       # llama extracted nothing
    ps = PostSession("house_rent", user)
    r = ps.step("gibberish")
    assert "located" in r            # area asked first
    assert "price" in r and "description" in r   # rest listed


def test_partial_then_fill(user):
    _llm(json.dumps({"area": "Bole"}),
         json.dumps({"price": "25k", "description": "nice flat"}))
    ps = PostSession("house_rent", user)
    r1 = ps.step("house in bole")
    assert "price" in r1             # next missing asked
    r2 = ps.step("25k, nice flat")
    assert "reach you at" in r2      # now at contact stage
    assert ps.stage == "contact"


def test_llm_garbage_reply_stays_collect(user):
    _llm("I don't understand", "not json at all")
    ps = PostSession("house_rent", user)
    assert "located" in ps.step("blah")
    assert ps.stage == "collect"


# ---------- description synthesis ----------

def test_description_only_missing_is_synthesized(user):
    _llm(json.dumps({"area": "CMC", "price": "30k",
                     "bedrooms": "3"}))
    ps = PostSession("house_rent", user)
    r = ps.step("3 bedroom house in CMC for 30k")
    assert "reach you at" in r       # skipped asking for desc
    d = ps.fields["description"]
    assert "CMC" in d and "30k" in d and "3" in d


# ---------- contact stage ----------

def test_use_own_contact_phone(user):
    _llm(json.dumps({"area": "Bole", "price": "20k",
                     "description": "flat"}),
         json.dumps({"use_own_contact": True}))
    ps = PostSession("house_rent", user)
    ps.step("flat in bole 20k")
    ps.step("use my number")
    assert ps.fields["contact"] == "0911"


def test_use_own_contact_email_only():
    uid = store.create_user(email="x@y.com", password="pw")
    u = store.user_for(store.issue_session(uid))
    _llm(json.dumps({"area": "Bole", "price": "20k",
                     "description": "flat"}),
         json.dumps({"use_own_contact": True}))
    ps = PostSession("house_rent", u)
    ps.step("flat")
    ps.step("use mine")
    assert ps.fields["contact"] == "x@y.com"


def test_new_contact_overrides(user):
    _llm(json.dumps({"area": "Bole", "price": "20k",
                     "description": "flat"}),
         json.dumps({"contact": "other@mail.com"}))
    ps = PostSession("house_rent", user)
    ps.step("flat")
    ps.step("use other@mail.com instead")
    assert ps.fields["contact"] == "other@mail.com"


# ---------- confirm / post ----------

def _ready(user):
    _llm(json.dumps({"area": "Bole", "price": "20k",
                     "description": "flat",
                     "contact": "0911"}),
         json.dumps({"confirmed": True}))
    ps = PostSession("house_rent", user)
    ps.step("flat in bole 20k, contact 0911")
    return ps


def test_confirm_posts_row(user):
    ps = _ready(user)
    r = ps.step("yes post it")
    assert "Posted" in r and ps.stage == "done"
    rows = store.listings("house_rent")
    assert len(rows) == 1
    assert rows[0]["area"] == "Bole" and rows[0]["active"] == 1
    assert rows[0]["user_id"] == user["id"]
    assert rows[0]["expires"] > time.time()   # ttl applied


def test_unclear_answer_at_confirm_stays(user):
    ps = _ready(user)
    _llm("{}")                        # no confirmed flag
    r = ps.step("hmm")
    assert "yes" in r.lower() and ps.stage == "confirm"
    assert store.listings("house_rent") == []


def test_no_duplicate_after_done(user):
    ps = _ready(user)
    ps.step("yes")
    _llm(json.dumps({"confirmed": True}))
    r = ps.step("yes again")          # tries to re-post
    assert "already posted" in r
    assert len(store.listings("house_rent")) == 1


def test_field_change_at_confirm_updates(user):
    ps = _ready(user)
    _llm(json.dumps({"price": "18k"}),
         json.dumps({"confirmed": True}))
    ps.step("actually make it 18k")   # still confirm stage, new val
    ps.step("yes")
    assert store.listings("house_rent")[0]["price"] == "18k"


# ---------- ttl ----------

def test_ttl_setting_controls_expiry(user):
    store.set_setting("post_ttl_days", "1")
    ps = _ready(user)
    ps.step("yes")
    row = store.listings("house_rent")[0]
    assert row["expires"] - row["created"] == pytest.approx(86400,
                                                          rel=1e-3)


def test_bad_ttl_falls_back_to_7(user):
    store.set_setting("post_ttl_days", "banana")
    ps = _ready(user)
    ps.step("yes")
    row = store.listings("house_rent")[0]
    assert row["expires"] - row["created"] == pytest.approx(
        7 * 86400, rel=1e-3)


def test_negative_ttl_falls_back(user):
    store.set_setting("post_ttl_days", "-3")
    ps = _ready(user)
    ps.step("yes")
    row = store.listings("house_rent")[0]
    assert row["expires"] > row["created"]


# ---------- misc ----------

def test_bad_kind_rejected(user):
    with pytest.raises(ValueError):
        PostSession("spaceships", user)


def test_house_sell_post(user):
    _llm(json.dumps({"area": "Ayat", "price": "8M",
                     "description": "G+1 villa", "bedrooms": "5",
                     "contact": "0911"}),
         json.dumps({"confirmed": True}))
    ps = PostSession("house_sell", user)
    ps.step("selling my villa")
    ps.step("yes")
    row = store.listings("house_sell")[0]
    assert row["bedrooms"] == "5" and row["price"] == "8M"


def test_post_normalizes_geo_phone_currency(user):
    """_post() resolves the area to a canonical city, E.164s the
    contact, and defaults currency to the deployment's."""
    _llm(json.dumps({"area": "bahir dar", "price": "1000",
                     "description": "2BR lakeside",
                     "contact": "0911223344"}),
         json.dumps({"confirmed": True}))
    ps = PostSession("house_rent", user)
    ps.step("2 bed house in bahir dar 1000, call 0911223344")
    ps.step("yes")
    row = store.listings("house_rent")[0]
    assert row["city"] == "Bahir Dar"
    assert row["region"] == "Amhara" and row["country"] == "ET"
    assert row["currency"] == "ETB"
    assert row["contact"] == "+251911223344"


def test_post_explicit_currency_kept(user):
    _llm(json.dumps({"area": "Bole", "price": "500",
                     "currency": "usd",
                     "description": "furnished", "contact": "x@y.z"}),
         json.dumps({"confirmed": True}))
    ps = PostSession("house_sell", user)
    ps.step("house in bole for $500, email x@y.z")
    ps.step("yes")
    row = store.listings("house_sell")[0]
    assert row["currency"] == "USD"
    assert row["contact"] == "x@y.z"     # unparseable stays raw
