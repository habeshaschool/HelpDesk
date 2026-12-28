"""FastAPI surface — text chat, voice chat, health, FAQ listing."""
from __future__ import annotations

import base64

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import agent, llm, stt, tickets, tts
from .knowledge import BIZ_DIR, FaqStore, get_store, pick_tenant
from .notify import notify_ticket
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

tickets.init()
app = FastAPI(title="HelpDesk", version="0.1.0")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/inbox", include_in_schema=False)
def inbox():
    return FileResponse(STATIC / "inbox.html")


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


def _ticket(slug: str, question: str, result: dict) -> None:
    if result["escalated"]:
        result["ticket"] = tickets.create(
            slug, question, result["lang"], result["sources"])
        notify_ticket(result["ticket"], slug, question)


# session memory — in-memory turn buffer, keyed by client session id
_SESSIONS: dict[str, list] = {}


def _history(session: str | None) -> list:
    return _SESSIONS.get(session, []) if session else []


def _remember(session: str | None, user_msg: str, reply: str) -> None:
    if session:
        h = _SESSIONS.setdefault(session, [])
        h += [{"role": "user", "content": user_msg},
              {"role": "assistant", "content": reply}]
        del h[:-16]  # keep last 8 turns


@app.post("/api/chat")
async def chat(body: ChatIn):
    slug, store = _route(body.message, body.biz)
    result = await run_in_threadpool(
        agent.answer, body.message, store, None, _history(body.session))
    result["biz"] = slug
    _remember(body.session, body.message, result["answer"])
    _ticket(slug, body.message, result)
    return await _with_voice(result, body.voice)


@app.post("/api/chat/audio")
async def chat_audio(file: UploadFile, voice: bool = True, biz: str = "auto",
                     session: str | None = None):
    data = await file.read()
    heard = await run_in_threadpool(
        stt.transcribe, data,
        "." + (file.filename or "ogg").rsplit(".", 1)[-1])
    if not heard["text"]:
        return {"transcript": "", "answer": "", "lang": "en",
                "escalated": True, "sources": [], "audio_b64": ""}
    slug, store = _route(heard["text"], biz)
    result = await run_in_threadpool(
        agent.answer, heard["text"], store, None, _history(session))
    result["transcript"] = heard["text"]
    result["biz"] = slug
    _remember(session, heard["text"], result["answer"])
    _ticket(slug, heard["text"], result)
    return await _with_voice(result, voice)


@app.get("/api/faqs")
def faqs(biz: str = "default"):
    store = get_store(biz)
    return [{"id": f.id, "category": f.category,
             "q_am": f.q_am, "q_en": f.q_en} for f in store.faqs]


@app.get("/api/biz")
def biz_list():
    return {"biz": sorted(p.stem for p in BIZ_DIR.glob("*.json"))}


@app.get("/api/tenants")
def tenants():
    """Tenant list for the inbox filter — JSON array."""
    return sorted(p.stem for p in BIZ_DIR.glob("*.json"))


@app.get("/api/tickets")
def ticket_list(biz: str = "all", status: str = "open"):
    return tickets.list_tickets(biz if biz != "all" else None, status)


class ResolveIn(BaseModel):
    answer: str
    answered_by: str = "staff"
    add_to_faq: bool = False


@app.post("/api/tickets/{ticket_id}/resolve")
def ticket_resolve(ticket_id: int, body: ResolveIn):
    t = tickets.resolve(ticket_id, body.answer, body.answered_by)
    if not t:
        return {"ok": False, "error": "ticket not found"}
    if body.add_to_faq:
        path = BIZ_DIR / f"{t['biz']}.json"
        if not path.exists():                      # default tenant file
            path = BIZ_DIR.parent / "faq.json" if t["biz"] == "default" else path
        tickets.promote_to_faq(t, body.answer, path)
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": llm.up()}
