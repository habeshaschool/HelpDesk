"""One LLM call — Ollama / OpenAI-compatible chat endpoint."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx

import config


def _headers() -> dict:
    """Bearer auth only when a key is set — Ollama needs none,
    hosted endpoints (Groq, OpenRouter) reject without it."""
    return {"Authorization": f"Bearer {config.LLM_API_KEY}"} \
        if config.LLM_API_KEY else {}


def chat(messages: list[dict], model: str | None = None,
         max_tokens: int = 400, timeout: int = 120,
         json_mode: bool = False) -> str:
    """messages = [{role, content}] → assistant text or ""."""
    body = {"model": model or config.MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "stream": False}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = httpx.post(f"{config.LLM_BASE_URL}/v1/chat/completions",
                   json=body, headers=_headers(), timeout=timeout)
    if r.status_code != 200:
        return ""
    return r.json()["choices"][0]["message"]["content"].strip()


def chat_full(messages: list[dict], tools: list[dict] | None = None,
              model: str | None = None, max_tokens: int = 400,
              timeout: int = 120) -> dict:
    """Raw message incl. tool_calls — the agent loop needs the
    whole message, not just text."""
    body = {"model": model or config.MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "stream": False}
    if tools:
        body["tools"] = tools
    r = httpx.post(f"{config.LLM_BASE_URL}/v1/chat/completions",
                   json=body, headers=_headers(), timeout=timeout)
    if r.status_code != 200:
        return {"role": "assistant", "content": ""}
    return r.json()["choices"][0]["message"]
