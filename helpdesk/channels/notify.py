"""Staff notifications — pushes escalated tickets to a staff Telegram
chat via the Bot API over plain HTTP (no extra dependency). Silent
no-op unless HELPDESK_TG_TOKEN + HELPDESK_STAFF_CHAT_ID are set."""
from __future__ import annotations

import json
import logging
import urllib.request

from .. import config

log = logging.getLogger(__name__)


def tg_send(chat_id: str, text: str) -> bool:
    if not config.TG_TOKEN:
        return False
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{config.TG_TOKEN}/sendMessage",
            json.dumps({"chat_id": chat_id, "text": text}).encode(),
            {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception:
        log.exception("telegram send failed")
        return False


def notify_ticket(ticket_id: int, biz: str, question: str) -> None:
    if not config.STAFF_CHAT_ID:
        return
    base = config.PUBLIC_URL or f"http://localhost:{config.PORT}"
    tg_send(config.STAFF_CHAT_ID,
            f"🎫 Ticket #{ticket_id} [{biz}]\n\n{question}\n\n"
            f"Answer at {base}/inbox")
