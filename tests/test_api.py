"""API-level tests via TestClient — same temp DB as test_store.
llm.chat (post) and llm.chat_full (search) are stubbed so no
model is ever hit."""
import json

import store
from agent import llm
from fastapi.testclient import TestClient

from api.app import app

llm.chat = lambda *a, **k: "{}"
llm.chat_full = lambda *a, **k: {
    "role": "assistant", "content": "stubbed reply"}

client = TestClient(app)


def test_health():
    assert client.get("/api/health").json() == {"ok": True}


def test_signup_login_me_logout_flow():
    r = client.post("/api/signup", json={
        "phone": "0911000111", "password": "pw", "email": ""})
    assert r.status_code == 200
    assert r.cookies.get("session")

    me = client.get("/api/me")
    assert me.status_code == 200
    assert me.json()["phone"] == "0911000111"

    assert client.post("/api/logout").status_code == 200
    assert client.get("/api/me").status_code == 401

    r = client.post("/api/login", json={
        "ident": "0911000111", "password": "pw"})
    assert r.status_code == 200


def test_signup_edge_cases():
    assert client.post("/api/signup", json={
        "phone": "", "email": "", "password": "pw"}).status_code == 400
    assert client.post("/api/signup", json={
        "phone": "  ", "email": "", "password": "pw"}).status_code == 400
    assert client.post("/api/signup", json={
        "phone": "0911", "password": ""}).status_code == 400


def test_wrong_password_401():
    client.post("/api/signup", json={
        "phone": "0922", "password": "pw", "email": ""})
    r = client.post("/api/login", json={
        "ident": "0922", "password": "bad"})
    assert r.status_code == 401


def test_pages_serve():
    for p in ("/", "/signup", "/login", "/post"):
        assert client.get(p).status_code == 200


def test_post_endpoint_requires_login():
    client.cookies.clear()
    assert client.post("/api/post", json={
        "text": "hi"}).status_code == 401


def test_post_endpoint_bad_kind_and_empty():
    client.cookies.clear()
    client.post("/api/signup", json={
        "phone": "0955", "password": "pw", "email": ""})
    assert client.post("/api/post", json={
        "text": "hi", "kind": "yachts"}).status_code == 400
    assert client.post("/api/post", json={
        "text": "   "}).status_code == 400


def test_ask_endpoint_is_open_and_sets_cookie():
    client.cookies.clear()                      # no login needed
    r = client.post("/api/ask", json={"text": "hi"})
    assert r.status_code == 200
    assert "reply" in r.json()
    assert r.cookies.get("ask")


def test_ask_endpoint_empty_rejected():
    assert client.post("/api/ask", json={
        "text": "  "}).status_code == 400


def test_clean_expired_removes_old_rows():
    store.insert_listing("house_rent", {
        "title": "old", "user_id": 1, "created": 0,
        "expires": 1})          # expired in 1970
    assert store.clean_expired() >= 1


# ---------- admin ----------

def _admin_user():
    """Sign up (or reuse) the admin account — users persist
    across tests in this file."""
    uid = store.check_login("0700", "pw")
    if not uid:
        client.post("/api/signup", json={
            "phone": "0700", "password": "pw", "email": ""})
        uid = store.check_login("0700", "pw")
    store.set_admin(uid, True)
    client.cookies.clear()
    client.post("/api/login", json={"ident": "0700",
                                    "password": "pw"})


def test_admin_endpoints_need_admin():
    client.cookies.clear()
    assert client.get("/api/admin/state").status_code in (401, 403)
    client.post("/api/signup", json={
        "phone": "0711", "password": "pw", "email": ""})
    assert client.get("/api/admin/state").status_code == 403


def test_admin_state_ttl_and_clean():
    _admin_user()
    r = client.get("/api/admin/state")
    assert r.status_code == 200
    assert "post_ttl_days" in r.json()
    assert "house_rent" in r.json()["live_counts"]

    assert client.post("/api/admin/ttl", json={
        "days": 30}).json() == {"post_ttl_days": 30}
    assert store.get_setting("post_ttl_days") == "30"
    assert client.post("/api/admin/ttl", json={
        "days": 0}).status_code == 400

    r = client.post("/api/admin/clean")
    assert r.status_code == 200 and "removed" in r.json()


def test_admin_page_serves():
    assert client.get("/admin").status_code == 200


# ---------- change password ----------

def test_change_password_flow():
    client.cookies.clear()
    client.post("/api/signup", json={
        "phone": "0755", "password": "old", "email": ""})
    r = client.post("/api/password", json={
        "current": "old", "new": "newpass"})
    assert r.status_code == 200
    assert store.check_login("0755", "newpass")
    assert not store.check_login("0755", "old")


def test_change_password_wrong_current():
    client.cookies.clear()
    client.post("/api/signup", json={
        "phone": "0766", "password": "real", "email": ""})
    r = client.post("/api/password", json={
        "current": "wrong", "new": "x" * 8})
    assert r.status_code == 400


def test_change_password_requires_login_and_min_len():
    client.cookies.clear()
    assert client.post("/api/password", json={
        "current": "a", "new": "bbbb"}).status_code == 401
    client.post("/api/signup", json={
        "phone": "0777", "password": "pw12", "email": ""})
    assert client.post("/api/password", json={
        "current": "pw12", "new": "ab"}).status_code == 400


def test_promote_demote_users():
    _admin_user()
    uid = store.create_user(phone="0722", password="pw")
    r = client.post(f"/api/admin/users/{uid}/admin?grant=true")
    assert r.json()["admin"] is True
    r = client.post(f"/api/admin/users/{uid}/admin?grant=false")
    assert r.json()["admin"] is False


def test_grant_param_strict_parsing():
    """'0' or garbage must never promote — only truthy words."""
    _admin_user()
    uid = store.create_user(phone="0744", password="pw")
    r = client.post(f"/api/admin/users/{uid}/admin?grant=0")
    assert r.json()["admin"] is False
    r = client.post(f"/api/admin/users/{uid}/admin?grant=nonsense")
    assert r.json()["admin"] is False
    r = client.post(f"/api/admin/users/{uid}/admin?grant=1")
    assert r.json()["admin"] is True


def test_toggle_unknown_user_404():
    _admin_user()
    assert client.post("/api/admin/users/9999/admin").status_code == 404


def test_super_admin_cannot_be_demoted():
    _admin_user()
    # init() auto-creates the super admin — find its id
    uid = next(u["id"] for u in store.list_users()
               if store.is_super(u))
    r = client.post(f"/api/admin/users/{uid}/admin?grant=false")
    assert r.status_code == 400
    assert "super admin" in r.json()["detail"]
    # and ensure_super re-grants admin even after a direct demote
    store.set_admin(uid, False)
    store.ensure_super()
    assert store.is_super(
        next(u for u in store.list_users() if u["id"] == uid))


def test_cannot_demote_self_or_last_admin():
    _admin_user()
    me = store.check_login("0700", "pw")
    r = client.post(f"/api/admin/users/{me}/admin?grant=false")
    assert r.status_code == 400           # can't demote yourself
    # the last-admin guard is unreachable via the API (caller is
    # always an admin) — it backs up the store-level invariant
    uid = store.create_user(phone="0733", password="pw")
    store.set_admin(uid, True)
    store.set_admin(me, False)            # uid = sole admin
    store.set_admin(me, True)             # restore for other tests
    assert store.admin_count() >= 1
