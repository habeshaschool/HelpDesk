"""Thin Ollama chat client — stdlib-shaped, swappable for any
OpenAI-compatible endpoint later."""
from __future__ import annotations

import httpx

from .. import config


def chat(messages: list[dict], model: str | None = None,
         max_tokens: int | None = None,
         json_mode: bool = False) -> str:
    """Single chat round-trip. Returns assistant content ("" on none)."""
    payload = {
        "model": model or config.MODEL or config.MODEL_EN,
        "messages": messages,
        "stream": False,
        "options": {
            "num_predict": max_tokens or config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
        },
    }
    if json_mode:
        payload["format"] = "json"
    r = httpx.post(f"{config.LLM_BASE_URL}/api/chat", json=payload,
                   timeout=config.LLM_TIMEOUT)
    r.raise_for_status()
    return (r.json().get("message") or {}).get("content") or ""


def up() -> bool:
    try:
        return httpx.get(f"{config.LLM_BASE_URL}/api/tags",
                         timeout=3).status_code == 200
    except httpx.HTTPError:
        return False
