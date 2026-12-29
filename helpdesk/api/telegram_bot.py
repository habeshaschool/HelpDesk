"""Telegram adapter — long-polls the Bot API and forwards everything
through the local HelpDesk HTTP API, so sessions, routing, tickets,
and voice behave identically to the web UI.

Run alongside the API:
    set HELPDESK_TG_TOKEN=<botfather token>
    python -m helpdesk.api.telegram_bot
"""
from __future__ import annotations

import base64
import json
import logging
import time
import urllib.parse
import urllib.request

from .. import config

log = logging.getLogger(__name__)
API = f"http://localhost:{config.PORT}"
TG = f"https://api.telegram.org/bot{config.TG_TOKEN}"

GREETING = ("ሰላም! እኔ የረዳት ቦት ነኝ። ጥያቄዎን በአማርኛ ወይም በእንግሊዝኛ ይጻፉ "
            "ወይም የድምፅ መልዕክት ይላኩ።\n"
            "Hello! Type your question in Amharic or English, "
            "or send a voice note.")


def _tg(method: str, payload: dict, timeout: int = 40) -> dict:
    req = urllib.request.Request(
        f"{TG}/{method}", json.dumps(payload).encode(),
        {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def _tg_file(file_id: str) -> bytes:
    info = _tg("getFile", {"file_id": file_id})
    path = info["result"]["file_path"]
    url = f"https://api.telegram.org/file/bot{config.TG_TOKEN}/{path}"
    return urllib.request.urlopen(url, timeout=60).read()


def _chat(message: str, session: str) -> dict:
    req = urllib.request.Request(
        f"{API}/api/chat",
        json.dumps({"message": message, "voice": True,
                    "biz": "auto", "session": session}).encode(),
        {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read())


def _chat_audio(data: bytes, ext: str, session: str) -> dict:
    boundary = "----hd" + str(int(time.time() * 1000))
    body = (f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="file"; filename="voice.{ext}"\r\n'
            f"Content-Type: audio/{ext}\r\n\r\n").encode() + data + \
           f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{API}/api/chat/audio?voice=true&biz=auto&session={session}",
        body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def _reply(chat_id: int, result: dict, transcript: str | None = None) -> None:
    if transcript:
        _tg("sendMessage", {"chat_id": chat_id,
                            "text": f"🎙 {transcript}"})
    text = result["answer"] or "…"
    if result.get("escalated"):
        text += f"\n\n🎫 Ticket #{result.get('ticket')} — a human will follow up."
    _tg("sendMessage", {"chat_id": chat_id, "text": text})
    if result.get("audio_b64"):
        mp3 = base64.b64decode(result["audio_b64"])
        boundary = "----hd" + str(int(time.time() * 1000))
        body = (f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="chat_id"\r\n\r\n{chat_id}\r\n'
                f"--{boundary}\r\nContent-Disposition: form-data; "
                f'name="audio"; filename="reply.mp3"\r\n'
                f"Content-Type: audio/mpeg\r\n\r\n").encode() + mp3 + \
               f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            f"{TG}/sendAudio", body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        urllib.request.urlopen(req, timeout=60)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    if not config.TG_TOKEN:
        raise SystemExit("set HELPDESK_TG_TOKEN first (@BotFather)")
    log.info("telegram bot polling → %s", API)
    offset = 0
    while True:
        try:
            r = _tg("getUpdates", {"offset": offset, "timeout": 30})
            for u in r.get("result", []):
                offset = u["update_id"] + 1
                m = u.get("message") or {}
                chat_id = m.get("chat", {}).get("id")
                session = f"tg-{chat_id}"
                if not chat_id:
                    continue
                log.info("msg from chat_id=%s: %r", chat_id,
                         (m.get("text") or "<voice>")[:40])
                try:
                    if m.get("text", "").startswith("/start"):
                        _tg("sendMessage", {"chat_id": chat_id,
                                            "text": GREETING})
                    elif m.get("voice") or m.get("audio"):
                        f = m.get("voice") or m.get("audio")
                        data = _tg_file(f["file_id"])
                        ext = "oga" if m.get("voice") else "mp3"
                        _reply(chat_id,
                               _chat_audio(data, ext, session), "...")
                    elif m.get("text"):
                        _reply(chat_id, _chat(m["text"], session))
                except Exception:
                    log.exception("message handling failed")
                    _tg("sendMessage",
                        {"chat_id": chat_id,
                         "text": "ይቅርታ፣ ችግር አጋጥሞብኝ — እንደገና ይሞክሩ። / "
                                 "Sorry, something went wrong — try again."})
        except Exception:
            log.exception("poll failed — retrying in 5s")
            time.sleep(5)


if __name__ == "__main__":
    main()
