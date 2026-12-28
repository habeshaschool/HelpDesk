"""Verification SMS — pluggable provider, dev-fallback otherwise.

Providers (HELPDESK_SMS_PROVIDER):
  africas_talking — real SMS incl. Ethiopia (api.africastalking.com);
    needs HELPDESK_SMS_USER (AT app username) + HELPDESK_SMS_KEY
  generic — POST {to, message} JSON to HELPDESK_SMS_URL (any gateway)
  off/unset — code is logged + returned in dev mode
"""
from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)

_PROVIDER = os.getenv("HELPDESK_SMS_PROVIDER", "").lower()
_USER = os.getenv("HELPDESK_SMS_USER", "")
_KEY = os.getenv("HELPDESK_SMS_KEY", "")
_URL = os.getenv("HELPDESK_SMS_URL", "")


def send_code(phone: str, code: str) -> bool:
    text = (f"Your HelpDesk verification code is {code}. "
            f"It expires in 15 minutes. የማረጋገጫ ኮድዎ: {code}")
    if _PROVIDER == "africas_talking":
        return _at(phone, text)
    if _PROVIDER == "generic" and _URL:
        return _generic(phone, text)
    log.warning("no SMS provider — verification code for %s: %s",
                phone, code)
    return False


def _at(phone: str, text: str) -> bool:
    try:
        data = urllib.parse.urlencode(
            {"username": _USER, "to": phone, "message": text}).encode()
        req = urllib.request.Request(
            "https://api.africastalking.com/version1/messaging", data,
            {"apiKey": _KEY, "Content-Type":
             "application/x-www-form-urlencoded", "Accept":
             "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=15).read())
        return "Recipients" in r.get("SMSMessageData", {})
    except Exception:
        log.exception("africastalking send failed")
        return False


def _generic(phone: str, text: str) -> bool:
    try:
        req = urllib.request.Request(
            _URL, json.dumps({"to": phone, "message": text}).encode(),
            {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=15)
        return True
    except Exception:
        log.exception("generic sms send failed")
        return False
