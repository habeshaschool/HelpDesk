"""Bot routing tests — _handle is pure python over stubbed llm.
No telegram calls, no model calls."""
import json

import pytest

import bot
import store
from agent import llm


@pytest.fixture(autouse=True)
def _clean():
    bot._search.clear(); bot._post.clear()
    bot._await_login.clear(); bot._await_kind.clear()
    yield
    with store._conn() as c:
        for t in ("users", "sessions", "settings", "tg_links",
                  *store.KIND_TABLES.values()):
            c.execute(f"DELETE FROM {t}")


def _llm(*payloads):
    """Post agent still extracts via llm.chat (JSON strings)."""
    out = iter(payloads)
    llm.chat = lambda *a, **k: next(out, "{}")


def _say(*texts):
    """Search agent replies via chat_full (message dicts)."""
    out = iter(texts)
    llm.chat_full = lambda *a, **k: {
        "role": "assistant", "content": next(out, "")}


CHAT = "555"


def test_start_greets():
    assert "ask me" in bot._handle(CHAT, "/start").lower()


def test_plain_text_goes_to_search():
    _say("Houses in Bole coming up.")
    r = bot._handle(CHAT, "house in bole")
    assert "Bole" in r


def test_post_requires_login():
    r = bot._handle(CHAT, "/post")
    assert "login <phone" in r
    assert CHAT in bot._await_login


def test_login_binds_then_kind_menu():
    store.create_user(phone="0911", password="pw")
    bot._handle(CHAT, "/post")
    r = bot._handle(CHAT, "login 0911 pw")
    assert "Logged in" in r and "What are you posting" in r
    assert store.tg_user(CHAT)["phone"] == "0911"


def test_login_bad_password():
    store.create_user(phone="0911", password="pw")
    bot._handle(CHAT, "/post")
    assert "Wrong" in bot._handle(CHAT, "login 0911 bad")
    assert CHAT in bot._await_login          # still waiting


def test_login_format_enforced():
    bot._await_login.add(CHAT)
    assert "one line" in bot._handle(CHAT, "0911")
    assert "one line" in bot._handle(CHAT, "login 0911")


def test_password_with_spaces_works():
    store.create_user(phone="0911", password="my pass")
    bot._handle(CHAT, "/post")
    r = bot._handle(CHAT, "login 0911 my pass")
    assert "Logged in" in r


def test_cancel_escapes_login_prompt():
    bot._handle(CHAT, "/post")              # enters login wait
    assert CHAT in bot._await_login
    r = bot._handle(CHAT, "/cancel")
    assert "Stopped" in r
    assert CHAT not in bot._await_login
    # normal text now goes to search, not the login trap


def test_linked_user_goes_straight_to_kind_menu():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    r = bot._handle(CHAT, "/post")
    assert "What are you posting" in r
    assert CHAT in bot._await_kind


def test_kind_pick_then_interview():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    bot._handle(CHAT, "/post")
    r = bot._handle(CHAT, "1")               # house_rent
    assert "Describe it" in r
    assert bot._post[CHAT].kind == "house_rent"


def test_bad_kind_pick_repeats_menu():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    bot._handle(CHAT, "/post")
    assert "What are you posting" in bot._handle(CHAT, "9")
    assert "What are you posting" in bot._handle(CHAT, "boat")


def test_post_session_receives_messages():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    bot._handle(CHAT, "/post")
    bot._handle(CHAT, "2")                   # house_sell
    _llm(json.dumps({"area": "Ayat"}))
    r = bot._handle(CHAT, "villa in ayat")
    assert CHAT in bot._post
    assert "price" in r or "Describe" in r   # still collecting


def test_cancel_stops_posting():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    bot._handle(CHAT, "/post")
    bot._handle(CHAT, "1")
    assert CHAT in bot._post
    r = bot._handle(CHAT, "/cancel")
    assert "Stopped" in r and CHAT not in bot._post


def test_done_post_clears_session():
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    bot._handle(CHAT, "/post")
    bot._handle(CHAT, "1")
    _llm(json.dumps({"area": "Bole", "price": "25k",
                     "description": "flat", "contact": "0911"}),
         json.dumps({"confirmed": True}))
    bot._handle(CHAT, "flat in bole 25k")
    r = bot._handle(CHAT, "yes")
    assert "Posted" in r and CHAT not in bot._post
    assert len(store.listings("house_rent")) == 1


def test_unknown_command_searches():
    _say("We have houses and cars — what do you need?")
    r = bot._handle(CHAT, "/whatever hello")
    # unknown slash text falls through to search
    assert "houses" in r
