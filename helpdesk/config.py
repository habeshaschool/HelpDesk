"""Runtime config — HELPDESK_* env vars, .env-compatible.

Same convention as TribalPilot: docker/compose picks up `.env`, so an
operator edits one file and the whole app follows.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()


def _ostr(name: str, default: str) -> str:
    v = os.getenv(f"HELPDESK_{name}")
    return v if v is not None else default


def _env(name: str, default, cast=int):
    v = os.getenv(f"HELPDESK_{name}")
    if v is None:
        return cast(default)
    try:
        return cast(v)
    except ValueError:
        log.warning("config: bad HELPDESK_%s=%r — using %s", name, v, default)
        return cast(default)


# --- LLM (Ollama or any OpenAI-compatible endpoint) ---
LLM_BASE_URL = _ostr("LLM_BASE_URL", "http://localhost:11434").rstrip("/")
MODEL_AM = _ostr("MODEL_AM", "amharic")
MODEL_EN = _ostr("MODEL_EN", "llama3.1:8b")
MODEL = os.getenv("HELPDESK_MODEL")  # if set, one model serves both languages

# --- retrieval / generation budgets ---
CTX_FAQ = _env("CTX_FAQ", 3)          # FAQ entries injected into prompt
MAX_TOKENS = _env("MAX_TOKENS", 600)
TEMPERATURE = _env("TEMPERATURE", 0.3, float)
LLM_TIMEOUT = _env("LLM_TIMEOUT", 120, float)

# --- voice ---
WHISPER = _ostr("WHISPER", "small")          # faster-whisper size; large-v3 = best Amharic
TTS = _ostr("TTS", "edge").lower()           # edge | off (local MMS-TTS planned)

# --- storage / serving ---
DB_FILE = Path(_ostr("DB", ROOT / "helpdesk.db"))
FAQ_JSON = ROOT / "helpdesk" / "data" / "faq.json"
PORT = _env("PORT", 8300)

# --- telegram ---
TG_TOKEN = _ostr("TG_TOKEN", "")            # @BotFather token — enables bot
STAFF_CHAT_ID = _ostr("STAFF_CHAT_ID", "")  # staff chat/group for ticket alerts
PUBLIC_URL = _ostr("PUBLIC_URL", "")        # e.g. tunnel URL — used in alerts
