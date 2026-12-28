"""FastAPI surface — text chat, voice chat, health, FAQ listing."""
from __future__ import annotations

import base64

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import agent, llm, stt, tts
from .knowledge import FaqStore, get_store, pick_tenant
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="HelpDesk", version="0.1.0")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatIn(BaseModel):
    message: str
    voice: bool = False
    biz: str = "auto"             # tenant slug, or "auto" = route to best match
    session: str | None = None    # reserved: session memory lands later


def _route(message: str, biz: str) -> tuple[str, object]:
    if biz == "auto":
        return pick_tenant(message)
    return biz, get_store(biz)


async def _with_voice(result: dict, want_voice: bool) -> dict:
    if want_voice:
        mp3 = await tts.synthesize_async(result["answer"], result["lang"])
        result["audio_b64"] = base64.b64encode(mp3).decode() if mp3 else ""
    return result


@app.post("/api/chat")
async def chat(body: ChatIn):
    slug, store = _route(body.message, body.biz)
    result = await run_in_threadpool(agent.answer, body.message, store)
    result["biz"] = slug
    return await _with_voice(result, body.voice)


@app.post("/api/chat/audio")
async def chat_audio(file: UploadFile, voice: bool = True, biz: str = "auto"):
    data = await file.read()
    heard = await run_in_threadpool(
        stt.transcribe, data,
        "." + (file.filename or "ogg").rsplit(".", 1)[-1])
    if not heard["text"]:
        return {"transcript": "", "answer": "", "lang": "en",
                "escalated": True, "sources": [], "audio_b64": ""}
    slug, store = _route(heard["text"], biz)
    result = await run_in_threadpool(agent.answer, heard["text"], store)
    result["transcript"] = heard["text"]
    result["biz"] = slug
    return await _with_voice(result, voice)


@app.get("/api/faqs")
def faqs(biz: str = "default"):
    store = get_store(biz)
    return [{"id": f.id, "category": f.category,
             "q_am": f.q_am, "q_en": f.q_en} for f in store.faqs]


@app.get("/api/biz")
def biz_list():
    from .knowledge import BIZ_DIR
    return {"biz": sorted(p.stem for p in BIZ_DIR.glob("*.json"))}


@app.get("/health")
def health():
    return {"ok": llm.up()}
