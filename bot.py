"""Telegram bot — long-poll adapter. Search is open to everyone;
/post links a telegram chat to an app account once, then runs the
same PostSession the web UI uses.

Run:  TG_TOKEN=... python bot.py
"""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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
_markups: dict[str, dict] = {}

_KINDS = {"1": "house_rent", "2": "house_sell"}
_KIND_MENU = ("What are you posting? Reply with a number:\n"
              "1 — house for rent\n2 — house for sale")

def _contact_kb(lang: str) -> dict:
    label = "ስልክ ቁጥሬን አጋር" if lang == "am" \
        else "Share my phone number"
    return {"keyboard": [[{"text": label,
                            "request_contact": True}]],
            "resize_keyboard": True,
            "one_time_keyboard": True}


_REMOVE_KB = {"remove_keyboard": True}


def _call(method: str, **kw) -> dict:
    r = httpx.post(f"{BASE}/{method}", json=kw, timeout=30)
    return r.json().get("result", {})


def _send(chat_id: str, text: str,
          markup: dict | None = None) -> None:
    kw = {"chat_id": chat_id, "text": text[:4096]}
    if markup:
        kw["reply_markup"] = markup
    _call("sendMessage", **kw)


# 4 workers match ollama's parallel slots — more just queue
# deeper on the GPU. A lock per chat keeps one user's messages
# ordered; different users run concurrently.
_pool = ThreadPoolExecutor(max_workers=4)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(chat_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(chat_id, threading.Lock())


def _dispatch(chat_id: str, handler, *args):
    # handler + args, not a closure — a lambda here would read
    # poll's loop vars at WORKER time, after they've moved on.
    # handlers take chat_id first — it's bound HERE, at call time
    def work() -> None:
        with _lock_for(chat_id):
            try:
                _call("sendChatAction", chat_id=chat_id,
                      action="typing")
                _send(chat_id, handler(chat_id, *args),
                      _markups.pop(chat_id, None))
            except Exception as e:
                print("handler error:", e)
                _send(chat_id, "Something broke — try again.")
    return _pool.submit(work)


def _start_post(chat_id: str, kind: str) -> str:
    user = store.tg_user(chat_id)
    _post[chat_id] = PostSession(kind, user)
    return ("Describe it in your own words — I'll ask for "
            "anything missing. (/cancel to stop)")


def _handle(chat_id: str, text: str) -> str:
    if text.startswith("/start"):
        return ("Selam — I find houses to rent or buy in "
                "Ethiopia.\nTry: \"2 bedroom house in Bole under "
                "40,000 birr\"\nHave a place to list? Just tell me "
                "— or send /post.")
    if text.startswith("/cancel"):
        _post.pop(chat_id, None)
        _await_kind.discard(chat_id)
        _await_login.discard(chat_id)
        return "Stopped. Back to searching."

    # ----- posting flow -----
    if text.startswith("/post"):
        return _post_gate(chat_id)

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
    reply = ss.step(text)
    # the model heard posting intent — hand off to the flow
    if ss._event == "post_intent":
        ss._event = None
        kind = ss._post_kind
        if store.tg_user(chat_id) and \
                kind in store.KIND_TABLES:
            return _start_post(chat_id, kind)
        return _post_gate(chat_id, ss._lang)
    # a miss is the moment posting matters most — advertise it
    if ss._event == "miss":
        hint = ("\n\nቤት አለዎት? /post ይላኩ" if ss._lang == "am"
                else "\n\nHave a place there? Send /post")
        reply += hint
    return reply


def _handle_contact(chat_id: str, contact: dict,
                    from_id) -> str:
    """Contact-share reply — the ONLY trusted identity is a
    self-share: contact.user_id must equal the sender's id, or
    anyone could post under a forwarded card's number."""
    if contact.get("user_id") != from_id:
        return ("That's not your own card — use the button to "
                "share your number, or send the login line.")
    phone = store.norm_phone(contact.get("phone_number") or "")
    uid = (phone and (store.user_by_phone(phone) or
                      store.create_tg_user(phone)))
    if not uid:
        return ("Couldn't read that number — send the login "
                "line instead.")
    store.tg_link(chat_id, uid)
    _await_login.discard(chat_id)
    _await_kind.add(chat_id)
    _markups[chat_id] = _REMOVE_KB
    return f"Account linked to {phone}. {_KIND_MENU}"


def _post_gate(chat_id: str, lang: str = "en") -> str:
    """Entry to posting — contact-share if unlinked, else the
    kind menu. Shared by /post and model-detected intent."""
    if not store.tg_user(chat_id):
        _await_login.add(chat_id)
        _markups[chat_id] = _contact_kb(lang)
        if lang == "am":
            return ("ቤት ለመለጠፍ — ከታች ያለውን ቁልፍ በመጫን "
                    "ስልክ ቁጥርዎን ያጋሩ።")
        return ("To post, tap the button below — sharing "
                "your number creates (or finds) your "
                "account.\nOr send one line for a website "
                "account:\nlogin <phone or email> <password>")
    _await_kind.add(chat_id)
    if lang == "am":
        return ("ምን ይለጥፋሉ? ቁጥር ይላኩ:\n"
                "1 — ቤት ለኪራይ\n2 — ቤት ለሽያጭ")
    return _KIND_MENU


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
                contact = msg.get("contact")
                from_id = msg.get("from", {}).get("id")
                if not chat_id or not (text or contact):
                    continue
                if contact:
                    _dispatch(chat_id, _handle_contact,
                              contact, from_id)
                else:
                    _dispatch(chat_id, _handle, text)
        except Exception as e:
            print("poll error:", e)
            time.sleep(3)


if __name__ == "__main__":
    store.init()
    poll()
