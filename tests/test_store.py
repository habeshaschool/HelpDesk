import time

import pytest

import store


@pytest.fixture(autouse=True)
def _clean():
    yield
    with store._conn() as c:
        for t in ("users", "sessions", "settings",
                  *store.KIND_TABLES.values()):
            c.execute(f"DELETE FROM {t}")


# ---------- init ----------

def test_tables_exist():
    with store._conn() as c:
        names = {r[0] for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "sessions", "settings",
            *store.KIND_TABLES.values()} <= names


def test_kind_columns_differ():
    with store._conn() as c:
        house = {r[1] for r in c.execute("PRAGMA table_info(house_rent)")}
        car = {r[1] for r in c.execute("PRAGMA table_info(car_sell)")}
    assert "bedrooms" in house and "mileage" in car


# ---------- users ----------

def test_signup_phone_only_and_login():
    uid = store.create_user(phone="0911", password="pw")
    assert uid and store.check_login("0911", "pw") == uid


def test_signup_email_only_and_login():
    uid = store.create_user(email="a@b.com", password="pw")
    assert uid and store.check_login("a@b.com", "pw") == uid


def test_signup_requires_identifier_and_password():
    assert store.create_user(password="pw") is None
    assert store.create_user(phone="0911") is None
    assert store.create_user() is None


def test_duplicate_phone_and_email_rejected():
    store.create_user(phone="0911", password="pw")
    store.create_user(email="a@b.com", password="pw")
    assert store.create_user(phone="0911", password="x") is None
    assert store.create_user(email="a@b.com", password="x") is None
    # a different phone+email pair is fine
    assert store.create_user(phone="0922", email="c@d.com",
                             password="x") is not None


def test_email_case_insensitive_login():
    uid = store.create_user(email="A@B.com", password="pw")
    assert store.check_login("a@b.com", "pw") == uid
    assert store.check_login("A@B.COM", "pw") == uid


def test_login_wrong_password_and_unknown():
    store.create_user(phone="0911", password="pw")
    assert store.check_login("0911", "nope") is None
    assert store.check_login("nobody", "pw") is None
    assert store.check_login("", "") is None


def test_password_hash_not_stored_plain():
    store.create_user(phone="0911", password="secret")
    with store._conn() as c:
        row = c.execute("SELECT pw_hash FROM users").fetchone()
    assert "secret" not in row["pw_hash"]


# ---------- sessions ----------

def test_session_roundtrip_and_drop():
    uid = store.create_user(phone="0911", password="pw")
    tok = store.issue_session(uid)
    u = store.user_for(tok)
    assert u and u["id"] == uid and u["phone"] == "0911"
    assert "pw_hash" not in u            # never leaks the hash
    store.drop_session(tok)
    assert store.user_for(tok) is None


def test_user_for_bad_and_empty_tokens():
    assert store.user_for(None) is None
    assert store.user_for("") is None
    assert store.user_for("nonexistent") is None


# ---------- listings ----------

def _fields(**kw):
    base = {"title": "t", "description": "d", "area": "Bole",
            "price": "25k", "contact": "0911", "user_id": 1,
            "created": time.time(), "expires": 0}
    return base | kw


def test_insert_each_kind_with_extras():
    h = store.insert_listing("house_rent", _fields(bedrooms="2"))
    c = store.insert_listing("car_sell",
                             _fields(make="Toyota", year="2015",
                                     mileage="90k"))
    assert h and c   # separate tables, separate rowid sequences
    row = store.listings("house_rent")[0]
    assert row["bedrooms"] == "2" and row["active"] == 1
    assert store.listings("car_sell")[0]["make"] == "Toyota"


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        store.insert_listing("boats", _fields())
    with pytest.raises(ValueError):
        store.listings("boats")


def test_missing_fields_default_empty():
    store.insert_listing("house_rent", {"user_id": 1})
    row = store.listings("house_rent")[0]
    assert row["area"] == "" and row["active"] == 1


def test_listings_active_filter():
    rid = store.insert_listing("house_rent", _fields())
    with store._conn() as c:
        c.execute("UPDATE house_rent SET active=0 WHERE id=?", (rid,))
    assert store.listings("house_rent") == []
    assert len(store.listings("house_rent", active_only=False)) == 1


def test_clean_expired_sweeps_all_kinds():
    old = time.time() - 100
    store.insert_listing("house_rent", _fields(expires=old))
    store.insert_listing("car_rent", _fields(expires=old))
    store.insert_listing("car_sell",
                         _fields(expires=time.time() + 1000))
    store.insert_listing("house_rent", _fields(expires=0))  # never
    assert store.clean_expired() == 2
    assert len(store.listings("house_rent")) == 1   # the expires=0 one
    assert len(store.listings("car_sell")) == 1


# ---------- settings ----------

def test_settings_roundtrip_and_default():
    assert store.get_setting("missing", "d") == "d"
    store.set_setting("post_ttl_days", "7")
    assert store.get_setting("post_ttl_days") == "7"
    store.set_setting("post_ttl_days", "14")     # replace works
    assert store.get_setting("post_ttl_days") == "14"
