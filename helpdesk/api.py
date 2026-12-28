"""FastAPI surface — text chat, voice chat, health, FAQ listing."""
from __future__ import annotations

import base64

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import agent, llm, stt, tts
from .knowledge import FaqStore
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="HelpDesk", version="0.1.0")
store = FaqStore()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatIn(BaseModel):
    message: str
    voice: bool = False
    session: str | None = None  # reserved: session memory lands later


async def _with_voice(result: dict, want_voice: bool) -> dict:
    if want_voice:
        mp3 = await tts.synthesize_async(result["answer"], result["lang"])
        result["audio_b64"] = base64.b64encode(mp3).decode() if mp3 else ""
    return result


@app.post("/api/chat")
async def chat(body: ChatIn):
    result = await run_in_threadpool(agent.answer, body.message, store)
    return await _with_voice(result, body.voice)


@app.post("/api/chat/audio")
async def chat_audio(file: UploadFile, voice: bool = True):
    data = await file.read()
    heard = await run_in_threadpool(
        stt.transcribe, data,
        "." + (file.filename or "ogg").rsplit(".", 1)[-1])
    if not heard["text"]:
        return {"transcript": "", "answer": "", "lang": "en",
                "escalated": True, "sources": [], "audio_b64": ""}
    result = await run_in_threadpool(agent.answer, heard["text"], store)
    result["transcript"] = heard["text"]
    return await _with_voice(result, voice)


@app.get("/api/faqs")
def faqs():
    return [{"id": f.id, "category": f.category,
             "q_am": f.q_am, "q_en": f.q_en} for f in store.faqs]


@app.get("/health")
def health():
    return {"ok": llm.up(), "faqs": len(store.faqs)}
