"""One LLM call — Ollama / OpenAI-compatible chat endpoint."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx

import config


def chat(messages: list[dict], model: str | None = None,
         max_tokens: int = 400, timeout: int = 120) -> str:
    """messages = [{role, content}] → assistant text or ""."""
    r = httpx.post(f"{config.LLM_BASE_URL}/v1/chat/completions",
                   json={"model": model or config.MODEL,
                         "messages": messages,
                         "max_tokens": max_tokens,
                         "temperature": 0.1,
                         "stream": False},
                   timeout=timeout)
    if r.status_code != 200:
        return ""
    return r.json()["choices"][0]["message"]["content"].strip()
