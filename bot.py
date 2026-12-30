"""Telegram bot — long-poll adapter. Search is open to everyone;
/post links a telegram chat to an app account once, then runs the
same PostSession the web UI uses.

Run:  TG_TOKEN=... python bot.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx

import config
import store
from agent.post import PostSession
from agent.search import SearchSession

BASE = f"https://api.telegram.org/bot{config.TG_TOKEN}"

_search: dict[str, SearchSession] = {}
_post: dict[str, PostSession] = {}
_await_login: set[str] = set()
_await_kind: set[str] = set()

_KINDS = {"1": "house_rent", "2": "house_sell",
          "3": "car_rent", "4": "car_sell"}
_KIND_MENU = ("What are you posting? Reply with a number:\n"
              "1 — house for rent\n2 — house for sale\n"
              "3 — car for rent\n4 — car for sale")


def _call(method: str, **kw) -> dict:
    r = httpx.post(f"{BASE}/{method}", json=kw, timeout=30)
    return r.json().get("result", {})


def _send(chat_id: str, text: str) -> None:
    _call("sendMessage", chat_id=chat_id, text=text[:4096])


def _start_post(chat_id: str, kind: str) -> str:
    user = store.tg_user(chat_id)
    _post[chat_id] = PostSession(kind, user)
    return ("Describe it in your own words — I'll ask for "
            "anything missing. (/cancel to stop)")


def _handle(chat_id: str, text: str) -> str:
    if text.startswith("/start"):
        return ("Hi — ask me about houses/cars to rent or buy.\n"
                "Commands: /post to add a listing, "
                "/cancel to stop posting.")
    if text.startswith("/cancel"):
        _post.pop(chat_id, None)
        _await_kind.discard(chat_id)
        _await_login.discard(chat_id)
        return "Stopped. Back to searching."

    # ----- posting flow -----
    if text.startswith("/post"):
        if not store.tg_user(chat_id):
            _await_login.add(chat_id)
            return ("Posting needs an account. Send one line:\n"
                    "login <phone or email> <password>\n"
                    "(sign up on the website first if needed)")
        _await_kind.add(chat_id)
        return _KIND_MENU

    if chat_id in _await_login:
        # 'login <ident> <password>' — password keeps its spaces
        parts = text.split(None, 2)
        if len(parts) == 3 and parts[0].lower() == "login":
            uid = store.check_login(parts[1], parts[2])
            if not uid:
                return "Wrong phone/email or password — try again."
            store.tg_link(chat_id, uid)
            _await_login.discard(chat_id)
            _await_kind.add(chat_id)
            return "Logged in. " + _KIND_MENU
        return ("Send it as one line: "
                "login <phone or email> <password>")

    if chat_id in _await_kind:
        kind = _KINDS.get(text.strip())
        if not kind:
            return _KIND_MENU
        _await_kind.discard(chat_id)
        return _start_post(chat_id, kind)

    if chat_id in _post:
        ps = _post[chat_id]
        reply = ps.step(text)
        if ps.stage == "done":
            del _post[chat_id]
        return reply

    # ----- default: search -----
    ss = _search.setdefault(chat_id, SearchSession())
    return ss.step(text)


def poll() -> None:
    # skip backlog — without this every restart replays
    # messages received while the bot was down
    last = _call("getUpdates", offset=-1, timeout=1) or []
    offset = last[-1]["update_id"] + 1 if last else 0
    print("bot polling…")
    while True:
        try:
            upds = _call("getUpdates", offset=offset,
                         timeout=25) or []
            for u in upds:
                offset = u["update_id"] + 1
                msg = u.get("message", {})
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = (msg.get("text") or "").strip()
                if chat_id and text:
                    try:
                        _send(chat_id, _handle(chat_id, text))
                    except Exception as e:
                        print("handler error:", e)
                        _send(chat_id, "Something broke — try again.")
        except Exception as e:
            print("poll error:", e)
            time.sleep(3)


if __name__ == "__main__":
    store.init()
    poll()
