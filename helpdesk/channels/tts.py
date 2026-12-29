"""Text-to-speech. Default provider: edge-tts (Microsoft neural voices —
real Amharic voices exist). Swap for local MMS-TTS on the production
server to keep everything offline; HELPDESK_TTS=off disables."""
from __future__ import annotations

import asyncio

from .. import config

VOICES = {"am": "am-ET-MekdesNeural", "en": "en-US-JennyNeural"}


async def synthesize_async(text: str, lang: str = "am") -> bytes:
    """Text → mp3 bytes. Empty bytes if TTS disabled or fails."""
    if config.TTS == "off" or not text.strip():
        return b""
    try:
        import edge_tts
        stream = edge_tts.Communicate(text, VOICES.get(lang, VOICES["en"]))
        chunks = [c["data"] async for c in stream.stream()
                  if c["type"] == "audio"]
        return b"".join(chunks)
    except Exception:
        return b""


def synthesize(text: str, lang: str = "am") -> bytes:
    """Sync wrapper for non-async callers (CLI, threadpool endpoints)."""
    return asyncio.run(synthesize_async(text, lang))
