"""FastAPI surface — auth + static pages for now."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import store
from agent.post import PostSession
from agent.search import SearchSession


@asynccontextmanager
async def _lifespan(_app):
    store.init()
    if n := store.clean_expired():
        print(f"cleaned {n} expired listings")
    yield

app = FastAPI(title="RentLink", lifespan=_lifespan)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "static")
COOKIE = "session"          # http-only cookie name


class AuthIn(BaseModel):
    ident: str = ""        # phone or email — whichever they gave
    phone: str = ""
    email: str = ""
    password: str = ""


def _login(user_id: int, resp: Response) -> dict:
    tok = store.issue_session(user_id)
    resp.set_cookie(COOKIE, tok, httponly=True, samesite="lax")
    return {"ok": True}


def current_user(req: Request) -> dict | None:
    return store.user_for(req.cookies.get(COOKIE))


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/signup")
def signup(body: AuthIn, resp: Response) -> dict:
    uid = store.create_user(phone=body.phone.strip(),
                            email=body.email.strip().lower(),
                            password=body.password)
    if not uid:
        raise HTTPException(400, "need phone or email + password, "
                                 "and not already registered")
    return _login(uid, resp)


@app.post("/api/login")
def login(body: AuthIn, resp: Response) -> dict:
    uid = store.check_login(body.ident.strip(), body.password)
    if not uid:
        raise HTTPException(401, "wrong phone/email or password")
    return _login(uid, resp)


@app.post("/api/logout")
def logout(req: Request, resp: Response) -> dict:
    store.drop_session(req.cookies.get(COOKIE, ""))
    resp.delete_cookie(COOKIE)
    return {"ok": True}


@app.get("/api/me")
def me(req: Request) -> dict:
    u = current_user(req)
    if not u:
        raise HTTPException(401, "not signed in")
    return {"id": u["id"], "phone": u["phone"], "email": u["email"]}


class ChatIn(BaseModel):
    text: str = ""
    kind: str = "house_rent"


_POSTERS: dict[int, PostSession] = {}   # per-user posting interview


@app.post("/api/post")
def post_chat(body: ChatIn, req: Request) -> dict:
    u = current_user(req)
    if not u:
        raise HTTPException(401, "log in to post")
    if body.kind not in store.KIND_TABLES:
        raise HTTPException(400, "unknown listing kind")
    ps = _POSTERS.get(u["id"])
    if not ps or ps.kind != body.kind or ps.stage == "done":
        ps = _POSTERS[u["id"]] = PostSession(body.kind, u)
    if not body.text.strip():
        raise HTTPException(400, "empty message")
    return {"reply": ps.step(body.text.strip()), "stage": ps.stage}


_ASKERS: dict[str, SearchSession] = {}   # anonymous search sessions


@app.post("/api/ask")
def ask_chat(body: ChatIn, req: Request, resp: Response) -> dict:
    """Open search — no login. Session lives in an 'ask' cookie."""
    if not body.text.strip():
        raise HTTPException(400, "empty message")
    sid = req.cookies.get("ask")
    if not sid:
        import secrets
        sid = secrets.token_hex(8)
        resp.set_cookie("ask", sid, httponly=True, samesite="lax")
    ss = _ASKERS.setdefault(sid, SearchSession())
    return {"reply": ss.step(body.text.strip())}


def _page(name: str) -> FileResponse:
    return FileResponse(os.path.join(STATIC, f"{name}.html"))


@app.get("/")
def index() -> FileResponse:
    return _page("index")


@app.get("/signup")
def signup_page() -> FileResponse:
    return _page("signup")


@app.get("/login")
def login_page() -> FileResponse:
    return _page("login")


@app.get("/post")
def post_page() -> FileResponse:
    return _page("post")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
