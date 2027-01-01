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
    bot._markups.clear()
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
    r = bot._handle(CHAT, "/start")
    assert "find houses" in r.lower() and "/post" in r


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
    _say("We have houses — what do you need?")
    r = bot._handle(CHAT, "/whatever hello")
    # unknown slash text falls through to search
    assert "houses" in r


def test_contact_share_creates_and_links():
    """Self-shared number → auto account → kind menu."""
    bot._handle(CHAT, "/post")
    r = bot._handle_contact(
        CHAT, {"user_id": 42, "phone_number": "+251911223344"}, 42)
    assert "Account linked" in r and "What are you posting" in r
    assert store.tg_user(CHAT)["phone"] == "+251911223344"
    assert CHAT in bot._await_kind
    assert CHAT not in bot._await_login


def test_contact_share_matches_existing_user():
    """Same number in another format → same account, not a dup."""
    uid = store.create_user(phone="0911223344", password="pw")
    r = bot._handle_contact(
        CHAT, {"user_id": 42, "phone_number": "+251911223344"}, 42)
    assert "Account linked" in r
    assert store.tg_user(CHAT)["id"] == uid


def test_forwarded_contact_rejected():
    """A card for someone else's number is NOT an identity."""
    r = bot._handle_contact(
        CHAT, {"user_id": 99, "phone_number": "+251911223344"}, 42)
    assert "not your own" in r
    assert store.tg_user(CHAT) is None


def test_tg_user_has_no_password_login():
    """'!tg' sentinel can never satisfy check_login."""
    store.create_tg_user("+251911223344")
    assert store.check_login("+251911223344", "anything") is None


def test_dispatch_runs_and_types(monkeypatch):
    """_dispatch → typing action + the reply, via stubbed tg."""
    sent = []
    monkeypatch.setattr(bot, "_call",
                        lambda m, **kw: sent.append((m, kw)) or {})
    f = bot._dispatch(CHAT, lambda *_: "hi")
    f.result(timeout=5)
    assert sent[0][0] == "sendChatAction"
    assert sent[1][0] == "sendMessage" and sent[1][1]["text"] == "hi"


def test_same_chat_serializes(monkeypatch):
    """Two messages from one user never interleave — the lock
    serializes them; different chats run in parallel."""
    monkeypatch.setattr(bot, "_call", lambda m, **kw: {})
    order = []
    import threading as th
    barrier = th.Barrier(2)

    def work(tag, wait=False):
        def _(*_args):
            if wait:
                barrier.wait(timeout=5)
            order.append(tag)
            return tag
        return _

    a = bot._dispatch(CHAT, work("a", wait=True))
    b = bot._dispatch("999", work("b", wait=True))
    c = bot._dispatch(CHAT, work("c"))
    a.result(timeout=5); b.result(timeout=5); c.result(timeout=5)
    # both first-tasks ran concurrently; 'c' waited on chat 555's lock
    assert order.index("c") > min(order.index("a"),
                                  order.index("b"))


def _intent_call(kind=""):
    """A chat_full stub that emits a start_posting tool call."""
    import agent.search as S
    orig = S.llm.chat_full
    S.llm.chat_full = lambda *a, **k: {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {
            "name": "start_posting",
            "arguments": json.dumps(
                {"kind": kind} if kind else {})}}]}
    return orig


def test_post_intent_routes_unlinked():
    """Model heard 'list mine' → unlinked user gets the
    contact-share prompt, not a search reply."""
    orig = _intent_call()
    import agent.search as S
    try:
        r = bot._handle(CHAT, "I have a house to rent out")
    finally:
        S.llm.chat_full = orig
    assert "sharing" in r and CHAT in bot._await_login


def test_post_intent_known_kind_skips_menu():
    """Linked user + kind arg → straight into the interview."""
    uid = store.create_user(phone="0911", password="pw")
    store.tg_link(CHAT, uid)
    orig = _intent_call("house_sell")
    import agent.search as S
    try:
        r = bot._handle(CHAT, "I want to sell my villa")
    finally:
        S.llm.chat_full = orig
    assert "Describe it" in r
    assert CHAT in bot._post


def test_post_gate_speaks_amharic():
    """Amharic intent → Amharic gate + Amharic share button."""
    r = bot._post_gate(CHAT, "am")
    assert "ስልክ" in r
    kb = bot._markups[CHAT]
    assert "ስልክ" in kb["keyboard"][0][0]["text"]
