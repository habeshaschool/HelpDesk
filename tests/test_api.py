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
