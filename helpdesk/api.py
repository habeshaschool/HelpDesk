"""FastAPI surface — chat/voice, auth, org admin, tickets, health."""
from __future__ import annotations

import base64

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import agent, llm, store, stt, tickets, tts
from .knowledge import FaqStore, get_store, pick_tenant
from .notify import notify_ticket
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"

tickets.init()
store.init()
app = FastAPI(title="HelpDesk", version="0.1.0")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/inbox", include_in_schema=False)
def inbox():
    return FileResponse(STATIC / "inbox.html")


@app.get("/org", include_in_schema=False)
def org_page():
    return FileResponse(STATIC / "org.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ---------- auth ----------

class AuthIn(BaseModel):
    email: str
    password: str
    org_slug: str | None = None   # signup: existing org to join
    org_name: str | None = None   # signup: create this org


def _me(request: Request) -> dict | None:
    return store.user_for(request.cookies.get("hd_session"))


def _require(request: Request) -> dict:
    u = _me(request)
    if not u or not u["org_slug"]:
        raise HTTPException(401, "sign in with an org first — /org")
    return u


@app.post("/api/signup")
def signup(body: AuthIn, response: Response):
    org = body.org_slug
    if body.org_name:  # register a new org alongside the account
        slug = (body.org_slug or
                body.org_name.lower().replace(" ", "-"))[:40]
        if not store.create_org(slug, body.org_name):
            raise HTTPException(400, "org slug taken or invalid")
        org = slug
    u = store.signup(body.email, body.password, org)
    if not u:
        raise HTTPException(409, "email already registered")
    token = store.login(body.email, body.password)
    response.set_cookie("hd_session", token, httponly=True,
                        samesite="lax")
    return u


@app.post("/api/login")
def login(body: AuthIn, response: Response):
    token = store.login(body.email, body.password)
    if not token:
        raise HTTPException(401, "bad email or password")
    response.set_cookie("hd_session", token, httponly=True,
                        samesite="lax")
    return store.user_for(token)


@app.post("/api/logout")
def do_logout(request: Request, response: Response):
    store.logout(request.cookies.get("hd_session", ""))
    response.delete_cookie("hd_session")
    return {"ok": True}


@app.get("/api/me")
def me(request: Request):
    return _me(request) or {"email": None}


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
    s = get_store(biz)
    return [{"id": f.id, "category": f.category,
             "q_am": f.q_am, "q_en": f.q_en} for f in s.faqs]


@app.get("/api/biz")
@app.get("/api/tenants")
def tenants():
    return {"biz": store.orgs()}


# ---------- org admin (teach your own agent) ----------

class FaqIn(BaseModel):
    id: str | None = None
    category: str = ""
    q_am: str = ""
    a_am: str = ""
    q_en: str = ""
    a_en: str = ""


@app.get("/api/org/faqs")
def org_faqs(request: Request):
    u = _require(request)
    return store.faq_rows(u["org_slug"])


@app.post("/api/org/faqs")
def org_faq_add(request: Request, body: FaqIn):
    u = _require(request)
    fid = store.add_faq(u["org_slug"], body.model_dump())
    return {"ok": True, "id": fid}


@app.delete("/api/org/faqs/{faq_id}")
def org_faq_del(request: Request, faq_id: str):
    u = _require(request)
    return {"ok": store.delete_faq(u["org_slug"], faq_id)}


@app.get("/api/tickets")
def ticket_list(request: Request, status: str = "open"):
    u = _require(request)
    return tickets.list_tickets(u["org_slug"], status)


class ResolveIn(BaseModel):
    answer: str
    answered_by: str = "staff"
    add_to_faq: bool = False


@app.post("/api/tickets/{ticket_id}/resolve")
def ticket_resolve(request: Request, ticket_id: int, body: ResolveIn):
    u = _require(request)
    t = tickets.resolve(ticket_id, body.answer,
                        body.answered_by or u["email"])
    if not t:
        return {"ok": False, "error": "ticket not found"}
    if body.add_to_faq:
        store.add_faq(t["biz"], {
            "id": f"ticket-{ticket_id}", "category": "answered",
            "q_am": t["question"], "a_am": body.answer,
            "q_en": t["question"], "a_en": body.answer})
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": llm.up()}
