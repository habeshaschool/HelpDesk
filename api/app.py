"""FastAPI surface — auth, agents, admin + static pages."""
import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
import store
from agent.post import PostSession
from agent.search import SearchSession

_SWEEP_SECS = 3600        # expiry sweep cadence
_stop = threading.Event()


def _sweeper():
    """Hourly expiry cleanup — sqlite has no TTL, and boot-time
    cleaning alone leaves dead rows up between restarts."""
    while not _stop.wait(_SWEEP_SECS):
        if n := store.clean_expired():
            print(f"sweeper cleaned {n} expired listings")


@asynccontextmanager
async def _lifespan(_app):
    store.init()
    if n := store.clean_expired():
        print(f"cleaned {n} expired listings")
    t = threading.Thread(target=_sweeper, daemon=True)
    t.start()
    yield
    _stop.set()

app = FastAPI(title="HelpDesk", lifespan=_lifespan)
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
    resp.set_cookie(COOKIE, tok, httponly=True, samesite="lax",
                    secure=config.SECURE_COOKIES)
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
    return {"id": u["id"], "phone": u["phone"], "email": u["email"],
            "admin": bool(u.get("admin"))}


class PwIn(BaseModel):
    current: str = ""
    new: str = ""


@app.post("/api/password")
def change_password(body: PwIn, req: Request) -> dict:
    u = current_user(req)
    if not u:
        raise HTTPException(401, "not signed in")
    ident = u["phone"] or u["email"]
    if not store.check_login(ident, body.current):
        raise HTTPException(400, "current password is wrong")
    if len(body.new) < 4:
        raise HTTPException(400, "new password too short")
    store.update_password(u["id"], body.new)
    return {"ok": True}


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
        resp.set_cookie("ask", sid, httponly=True, samesite="lax",
                        secure=config.SECURE_COOKIES)
    ss = _ASKERS.setdefault(sid, SearchSession())
    reply = ss.step(body.text.strip())
    if ss._event == "post_intent":
        ss._event = None
        reply += ("\n\nHead to the Post yours tab ↑ to list it "
                  "here.")
    return {"reply": reply}


# ---------- admin ----------

def _admin(req: Request) -> dict:
    u = current_user(req)
    if not u or not u.get("admin"):
        raise HTTPException(403, "admin only")
    return u


@app.get("/api/admin/state")
def admin_state(req: Request) -> dict:
    _admin(req)
    counts = store.live_counts()
    users = store.list_users()
    for u in users:
        u["super"] = store.is_super(u)
    return {"post_ttl_days": store.get_setting("post_ttl_days", "7"),
            "live_counts": counts,
            "users": users}


class TtlIn(BaseModel):
    days: int


@app.post("/api/admin/ttl")
def admin_ttl(body: TtlIn, req: Request) -> dict:
    _admin(req)
    if body.days <= 0:
        raise HTTPException(400, "days must be > 0")
    store.set_setting("post_ttl_days", str(body.days))
    return {"post_ttl_days": body.days}


@app.post("/api/admin/clean")
def admin_clean(req: Request) -> dict:
    _admin(req)
    return {"removed": store.clean_expired()}


@app.post("/api/admin/users/{uid}/admin")
def admin_toggle(uid: int, req: Request) -> dict:
    """Promote/demote — admins only, and you can't cut the branch
    you're standing on (self-demotion or the last admin)."""
    me = _admin(req)
    target = next((u for u in store.list_users() if u["id"] == uid),
                  None)
    if not target:
        raise HTTPException(404, "no such user")
    grant = req.query_params.get("grant", "true").lower() \
        in ("1", "true", "yes")   # '0'/'banana' → demote, never grant
    if not grant:
        if store.is_super(target):
            raise HTTPException(400, "can't demote the super admin")
        if uid == me["id"]:
            raise HTTPException(400, "can't demote yourself")
        if target["admin"] and store.admin_count() <= 1:
            raise HTTPException(400, "can't demote the last admin")
    store.set_admin(uid, grant)
    return {"id": uid, "admin": grant}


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


@app.get("/admin")
def admin_page() -> FileResponse:
    return _page("admin")


@app.get("/account")
def account_page() -> FileResponse:
    return _page("account")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
