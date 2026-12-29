"""FastAPI surface — chat/voice, auth, org admin, tickets, health."""
from __future__ import annotations

import base64
import json
import logging
import re

import httpx

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import agent, config, store, tickets
from ..agent import llm, prompts
from ..agent.knowledge import get_store, pick_tenant
from ..channels import sms, stt, tts
from ..channels.notify import notify_ticket
from pathlib import Path

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent.parent / "static"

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
    phone: str
    password: str
    confirm: str | None = None    # signup: password confirmation


class VerifyIn(BaseModel):
    phone: str
    code: str | None = None       # None → resend flow


class OrgIn(BaseModel):
    name: str
    slug: str | None = None
    category: str = ""
    phone: str = ""
    area: str = ""
    address: str = ""
    description: str = ""
    hours: str = ""
    url: str = ""


def _me(request: Request) -> dict | None:
    return store.user_for(request.cookies.get("hd_session"))


def _require(request: Request) -> dict:
    u = _me(request)
    if not u:
        raise HTTPException(401, "sign in first — /org")
    return u


def _require_org(request: Request) -> dict:
    u = _require(request)
    if not u["org_slug"]:
        raise HTTPException(403, "create your organization first")
    return u


@app.post("/api/signup")
def signup(body: AuthIn):
    if body.confirm is not None and body.password != body.confirm:
        raise HTTPException(400, "passwords don't match")
    if len(body.password) < 6:
        raise HTTPException(400, "password too short (min 6)")
    code = store.signup(body.phone, body.password)
    if code is None:
        raise HTTPException(409, "phone already registered")
    if code is False:
        raise HTTPException(400, "invalid phone — use 09XX XXX XXX")
    sent = sms.send_code(body.phone, code)
    out = {"ok": True, "sms_sent": sent}
    if not sent:
        out["dev_code"] = code     # no SMTP in dev — show instead
    return out


@app.post("/api/verify")
def verify(body: VerifyIn, response: Response):
    if not store.verify(body.phone, body.code):
        raise HTTPException(400, "wrong or expired code")
    token = store.session_for_phone(body.phone)
    response.set_cookie("hd_session", token, httponly=True, samesite="lax")
    return store.user_for(token)


@app.post("/api/resend")
def resend(body: VerifyIn):
    code = store.resend_code(body.phone)
    if not code:
        raise HTTPException(404, "no unverified account for that phone")
    sent = sms.send_code(body.phone, code)
    out = {"ok": True, "sms_sent": sent}
    if not sent:
        out["dev_code"] = code
    return out


@app.post("/api/login")
def login(body: AuthIn, response: Response):
    token, err = store.login(body.phone, body.password)
    if not token:
        if err == "unverified":
            raise HTTPException(403, "unverified")
        raise HTTPException(401, "bad phone or password")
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
    return _me(request) or {"phone": None}


@app.post("/api/org/create")
def org_create(request: Request, body: OrgIn):
    u = _require(request)
    if u["org_slug"]:
        return {"ok": True, "org_slug": u["org_slug"]}
    slug = (body.slug or body.name.lower()
            .replace(" ", "-"))[:40]
    if slug in store.orgs():
        raise HTTPException(409, {
            "msg": f"'{slug}' is already registered — sign in with "
                   "the phone that owns it, or pick a different name.",
            "similar": []})
    similar = store.similar_orgs(slug) or store.similar_orgs(body.name)
    if similar:
        raise HTTPException(409, {
            "msg": "a similar organization is already registered — "
                   "if it's yours, sign in with that phone; otherwise "
                   "give yours a more distinct name.",
            "similar": similar})
    if not store.create_org(slug, body.name,
                            **body.model_dump(exclude={"name", "slug"})):
        raise HTTPException(400, "invalid org name — use letters, "
                             "numbers, hyphens")
    store.set_user_org(u["id"], slug)
    return {"ok": True, "org_slug": slug}


@app.get("/api/orgs")
def public_orgs():
    """The public directory — what a yellow-pages user can browse."""
    return [{"slug": r["slug"], "name": r["name"],
             "category": r["category"], "area": r["area"],
             "phone": r["phone"], "description": r["description"],
             "hours": r["hours"], "url": r["url"]}
            for r in store.org_rows() if r["slug"] != "default"]


@app.get("/api/org/profile")
def org_profile_get(request: Request):
    u = _require_org(request)
    return store.org_profile(u["org_slug"]) or {}


@app.patch("/api/org/profile")
def org_profile_patch(request: Request, body: dict):
    u = _require_org(request)
    store.update_org_profile(u["org_slug"], body)
    return {"ok": True}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatIn(BaseModel):
    message: str
    voice: bool = False
    biz: str = "auto"             # tenant slug, or "auto" = route to best match
    session: str | None = None    # reserved: session memory lands later


def _route(message: str, biz: str, session: str | None = None
           ) -> tuple[str, object]:
    if biz == "auto":
        # an org named in THIS question wins over the session pin —
        # otherwise knowledge would be searched on the stale store
        named = agent.tools.named_org(message)
        if named:
            return named["slug"], get_store(named["slug"])
        f = _focus_of(session)
        if f:                    # drill-down: stay on the pinned org
            return f, get_store(f)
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


# session memory — turn buffer + focus org per client session id,
# persisted in the chat_state table so restarts keep the context


def _state(session: str | None) -> dict:
    return store.chat_state(session) if session else \
        {"history": [], "focus": ""}


def _history(session: str | None) -> list:
    return _state(session)["history"]


def _focus_of(session: str | None) -> str:
    return _state(session)["focus"]


def _remember(session: str | None, user_msg: str, reply: str) -> None:
    if session:
        st = _state(session)
        h = st["history"] + [{"role": "user", "content": user_msg},
                             {"role": "assistant", "content": reply}]
        del h[:-16]  # keep last 8 turns
        store.chat_state_put(session, h, st["focus"])


def _apply_focus(session: str | None, result: dict) -> None:
    """Drill-down: once a turn lands on a specific org, the session
    keeps asking THAT org until the user names a different one."""
    if session and result.get("focus"):
        st = _state(session)
        store.chat_state_put(session, st["history"], result["focus"])


@app.post("/api/chat")
async def chat(body: ChatIn):
    slug, store = _route(body.message, body.biz, body.session)
    result = await run_in_threadpool(
        agent.answer, body.message, store, _history(body.session),
        _focus_of(body.session))
    # the graph may re-resolve the org (user names a different one
    # while focused) — tickets/labels follow the resolved org
    result["biz"] = result.get("focus") or slug
    _apply_focus(body.session, result)
    _remember(body.session, body.message, result["answer"])
    _ticket(result["biz"], body.message, result)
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
    slug, store = _route(heard["text"], biz, session)
    result = await run_in_threadpool(
        agent.answer, heard["text"], store, _history(session),
        _focus_of(session))
    result["transcript"] = heard["text"]
    result["biz"] = result.get("focus") or slug
    _apply_focus(session, result)
    _remember(session, heard["text"], result["answer"])
    _ticket(result["biz"], heard["text"], result)
    return await _with_voice(result, voice)


@app.get("/api/knowledge")
def knowledge(biz: str = "default"):
    s = get_store(biz)
    return [{"id": f.id, "category": f.category,
             "text_en": f.text_en, "text_am": f.text_am}
            for f in s.facts]


@app.get("/api/biz")
@app.get("/api/tenants")
def tenants():
    return {"biz": store.orgs()}


# ---------- org admin (teach your own agent) ----------

class FactIn(BaseModel):
    id: str | None = None
    category: str = ""
    text_en: str = ""
    text_am: str = ""


@app.get("/api/org/knowledge")
def org_knowledge(request: Request):
    u = _require_org(request)
    return store.knowledge_rows(u["org_slug"])


@app.post("/api/org/knowledge")
def org_fact_add(request: Request, body: FactIn):
    u = _require_org(request)
    fid = store.add_fact(u["org_slug"], body.model_dump())
    return {"ok": True, "id": fid}


@app.put("/api/org/knowledge/{fact_id}")
def org_fact_update(request: Request, fact_id: str, body: FactIn):
    u = _require_org(request)
    d = body.model_dump()
    d["id"] = fact_id                   # INSERT OR REPLACE on same id
    store.add_fact(u["org_slug"], d, "manual")
    return {"ok": True, "id": fact_id}


@app.delete("/api/org/knowledge/{fact_id}")
def org_fact_del(request: Request, fact_id: str):
    u = _require_org(request)
    return {"ok": store.delete_fact(u["org_slug"], fact_id)}


# --- teach: paste/upload content → staged draft facts → apply --------

_TEACH_SYS = prompts.TEACH

# essential-info checklist — probed deterministically against the
# document + the org's profile + its existing knowledge. Whatever isn't
# covered anywhere becomes an interview question for the owner.
_ESSENTIAL = [
    ("services",
     r"service|offer|deliver|አገልግሎት|እናቀርባለን|ፕሮዳክት|product",
     "ዋና ዋና አገልግሎቶቻችሁ ምንድናቸው?", "What are your main services?"),
    ("hours",
     r"hour|ሰዓት|open|close|ይከፈታል|ይዘጋል|\b(am|pm)\b|\d{1,2}:\d{2}|"
     r"ሰኞ|ቅዳሜ|እሁድ|monday|sunday",
     "የሥራ ሰዓታችሁ ምንድን ነው?", "What are your working hours?"),
    ("address",
     r"address|locat|አድራሻ|ይገኛል|ቦሌ|bole|አዲስ አበባ|addis|ቤት ሂ|floor",
     "የት ነው የምትገኙት? (አድራሻ)", "Where are you located? (address)"),
    ("contact",
     r"phone|ስልክ|contact|እውቂያ|email|ኢሜይል|telegram|ቴሌግራም|"
     r"\+251|09\d{2}",
     "ደንበኞች እንዴት ሊያገኙዎት ይችላሉ? (ስልክ/ኢሜይል)",
     "How can customers reach you? (phone/email)"),
    ("pricing",
     r"price|ዋጋ|birr|ብር|cost|ክፍያ|fee|rate|ETB|\$\d",
     "ዋጋዎቻችሁ እንዴት ናቸው?", "What are your prices?"),
    ("payment",
     r"telebirr|ቴሌብር|cash|ጥሬ ገንዘብ|bank|ባንክ|cbe|amole|አሞሌ|"
     r"card|ካርድ|pay",
     "ምን አይነት ክፍያ ይቀበላሉ?", "What payment methods do you accept?"),
    ("service_area",
     r"area|ክልል|region|deliver.*to|አገልግሎት ክልል|nationwide|መላ "
     r"ኢትዮጵያ|addis ababa|አዲስ አበባ|oromia|amhara",
     "ለየትኛው ክልል አገልግሎት ይሰጣሉ?", "Which areas do you serve?"),
]


def _coverage_haystack(slug: str, extra: str) -> str:
    """Everything the org already knows — this doc + its existing
    knowledge — lowercased for checklist probing."""
    parts = [extra]
    parts += [f"{r['text_am']} {r['text_en']}"
              for r in store.knowledge_rows(slug)]
    return " ".join(parts).lower()


def _missing(slug: str, doc: str) -> list[dict]:
    hay = _coverage_haystack(slug, doc)
    return [{"q_am": q_am, "q_en": q_en, "topic": topic}
            for topic, probe, q_am, q_en in _ESSENTIAL
            if not re.search(probe, hay)]


def _teach_llm(text: str) -> str:
    # english model + forced-JSON: the 4B amharic model can't emit
    # structured output; source-language text is preserved either way
    return llm.chat([
        {"role": "system", "content": _TEACH_SYS},
        {"role": "user", "content": text[:15000]}],
        model=config.MODEL or config.MODEL_EN,
        max_tokens=3200, json_mode=True)


def _line_facts(text: str) -> list[dict]:
    """Fact-preserving fallback: one staged row per substantive source
    line, copied verbatim so a weak LLM can't invent."""
    from .detect import detect_lang
    out = []
    for line in re.split(r"\r?\n", text):
        s = " ".join(line.strip().split())
        if len(s) < 12:
            continue
        row = {"category": "line-fact", "text_en": "", "text_am": ""}
        row["text_am" if detect_lang(s) == "am" else "text_en"] = s
        out.append(row)
        if len(out) >= 15:
            break
    return out


class TeachIn(BaseModel):
    text: str


def _parse_facts(raw: str) -> list[dict]:
    rows = []
    try:                                     # clean JSON of any shape
        obj = json.loads(raw)
        if isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict):
            rows = (obj.get("facts") or obj.get("faqs")
                    or ([obj] if any(k in obj for k in
                        ("text_en", "text_am", "q_am", "q_en",
                         "a_am", "a_en")) else []))
    except Exception:
        i, j = raw.find("["), raw.rfind("]")  # prose-wrapped array
        if 0 <= i < j:
            try:
                rows = json.loads(raw[i:j + 1])
            except Exception:
                pass
        if not rows:                          # salvage bare objects
            for m in re.finditer(r"\{[^{}]*\}", raw):
                try:
                    rows.append(json.loads(m.group()))
                except Exception:
                    pass
    out, seen = [], set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        # legacy q/a output folds into the fact text — "Q — A"
        en = (r.get("text_en") or "").strip() or " — ".join(
            t for t in (r.get("q_en", "").strip(),
                        r.get("a_en", "").strip()) if t)
        am = (r.get("text_am") or "").strip() or " — ".join(
            t for t in (r.get("q_am", "").strip(),
                        r.get("a_am", "").strip()) if t)
        key = (en or am).lower()
        if not key or key in seen:
            continue                     # dedupe — small models loop
        seen.add(key)
        # junk guard: a 'fact' that's only a question carries nothing
        if len((en or am).strip().rstrip("?").strip()) < 4:
            continue
        out.append({"category": str(r.get("category", "")),
                    "text_en": en, "text_am": am})
    return out[:20]


_QNUM = re.compile(r"^\s*(?:\d+[.)]\s*|Q[:.]\s*)(.{10,200}?\?)\s*$")


def _explicit_faqs(text: str) -> list[dict]:
    """Verbatim extraction when the document already contains an FAQ
    section ('1. Question?\\nAnswer…', 'Q: …? A: …'). Deterministic —
    a weak LLM would mangle what a regex reads perfectly."""
    lines = [l.rstrip() for l in text.splitlines()]
    out = []
    for i, line in enumerate(lines):
        m = _QNUM.match(line)
        if not m:
            continue
        ans = []
        for nxt in lines[i + 1:]:
            if _QNUM.match(nxt):
                break
            if nxt.strip():
                ans.append(nxt.strip())
            elif ans:                      # blank line ends the answer
                break
        a = " ".join(ans).strip()
        a = re.sub(r"^A[:.]\s*", "", a)
        if len(a) > 20:
            out.append({"category": "faq",
                        "text_en": f"{m.group(1).strip()} — {a}",
                        "text_am": ""})
        if len(out) >= 15:
            break
    return out


def _answer_tokens(s: str) -> frozenset:
    return frozenset(t for t in re.findall(r"\w+", s.lower())
                     if len(t) > 3)


def _degenerate(rows: list[dict]) -> bool:
    """True when rows parrot each other — the classic small-model
    collapse ('አንድ አምጥታ አማካይ አስተዋሕዶ' repeated across entries)."""
    sets = [_answer_tokens(f"{r['text_am']} {r['text_en']}") for r in rows]
    sets = [s for s in sets if len(s) >= 4]
    if len(sets) < 3:
        return False
    similar = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            if u and len(sets[i] & sets[j]) / len(u) > 0.6:
                similar += 1
    return similar >= len(sets) - 1   # most pairs parrot each other


_TRANS_SYS = prompts.TRANS_PAIRS


def _fill_side(rows: list[dict], src_l: str, dst_l: str,
               model: str, dst_name: str) -> None:
    """Translate rows that have the src side but lack the dst side."""
    need = [r for r in rows
            if r[f"text_{src_l}"] and not r[f"text_{dst_l}"]]
    if not need:
        return
    src = [{"text": r[f"text_{src_l}"]} for r in need]
    try:
        raw = llm.chat([
            {"role": "system",
             "content": _TRANS_SYS + f" Translate into {dst_name}."},
            {"role": "user",
             "content": json.dumps(src, ensure_ascii=False)}],
            model=model, max_tokens=3200, json_mode=True)
        outs = (json.loads(raw).get("facts")) or []
        for r, t in zip(need, outs):
            if isinstance(t, dict):
                r[f"text_{dst_l}"] = r[f"text_{dst_l}"] or \
                    str(t.get("text", ""))
    except Exception:
        log.exception("draft %s translation failed — rows stay %s-only",
                      dst_l, src_l)


def _translate_rows(rows: list[dict]) -> list[dict]:
    """Every draft ends bilingual: fill text_am from EN via the AM
    model (translates reliably), and text_en from AM via the EN model.
    Best-effort — failed sides stay empty rather than risk junk."""
    _fill_side(rows, "en", "am", config.MODEL or config.MODEL_AM,
               "Amharic")
    _fill_side(rows, "am", "en", config.MODEL or config.MODEL_EN,
               "English")
    return rows


def _teach(slug: str, text: str) -> dict:
    rows = _explicit_faqs(text)
    if len(rows) < 3:                    # no structured FAQ section
        raw = _teach_llm(text)
        rows = _parse_facts(raw)
        if _degenerate(rows):            # model collapsed — don't
            rows = []                    # stage parroted nonsense
    if len(rows) < 3:
        rows += _line_facts(text)
    rows = _translate_rows(rows)
    return {"staged": rows[:20], "missing": _missing(slug, text)}


@app.post("/api/org/teach")
def org_teach(request: Request, body: TeachIn):
    """Draft facts from pasted text — staged, nothing saved until
    the owner applies via /api/org/knowledge/bulk."""
    u = _require_org(request)
    return _teach(u["org_slug"], body.text)


def _html_text(html: str) -> str:
    from html.parser import HTMLParser

    class Collect(HTMLParser):
        SKIP = {"script", "style", "noscript", "head"}

        def __init__(self):
            super().__init__()
            self.parts, self.skip = [], 0

        def handle_starttag(self, tag, _):
            if tag in self.SKIP:
                self.skip += 1
            elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
                self.parts.append("\n")

        def handle_endtag(self, tag):
            if tag in self.SKIP and self.skip:
                self.skip -= 1

        def handle_data(self, data):
            if not self.skip:
                self.parts.append(data)

    p = Collect()
    p.feed(html)
    lines = (" ".join(l.split()) for l in "".join(p.parts).split("\n"))
    return "\n".join(l for l in lines if len(l) > 3)


class TeachUrlIn(BaseModel):
    url: str


@app.post("/api/org/teach/url")
def org_teach_url(request: Request, body: TeachUrlIn):
    """Fetch a page and teach from it — 'learn my website' input."""
    u = _require_org(request)
    url = body.url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise HTTPException(400, "url must start with http:// or https://")
    try:
        r = httpx.get(url, timeout=20, follow_redirects=True,
                      headers={"User-Agent": "HelpDesk-Teach/1.0"})
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(400, f"fetch failed: {e}")
    text = _html_text(r.text) if "html" in r.headers.get(
        "content-type", "") else r.text
    if len(text) < 40:
        raise HTTPException(400, "page yielded too little text")
    return {**_teach(u["org_slug"], text), "chars": len(text)}


@app.post("/api/org/teach/file")
async def org_teach_file(request: Request, file: UploadFile):
    u = _require_org(request)
    data = await file.read()
    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        try:
            import pypdf, io
            text = "\n".join(p.extract_text() or "" for p in
                             pypdf.PdfReader(io.BytesIO(data)).pages)
        except ImportError:
            raise HTTPException(400, "PDF support needs: pip install pypdf")
    else:
        text = data.decode("utf-8", errors="replace")
    return {**_teach(u["org_slug"], text), "chars": len(text)}


class BulkFactsIn(BaseModel):
    facts: list[FactIn]
    source: str = "teach"


@app.post("/api/org/knowledge/bulk")
def org_facts_bulk(request: Request, body: BulkFactsIn):
    u = _require_org(request)
    slug = u["org_slug"]
    existing = {(r["text_en"] or r["text_am"]).strip().lower()
                for r in store.knowledge_rows(slug)}
    ids, dupes = [], 0
    for f in body.facts:
        d = f.model_dump()
        key = (d.get("text_en") or d.get("text_am") or "").strip().lower()
        if key and key in existing:
            dupes += 1
            continue
        existing.add(key)
        ids.append(store.add_fact(slug, d, body.source))
    return {"ok": True, "added": len(ids), "skipped_dupes": dupes,
            "ids": ids}


class TeachAskIn(BaseModel):
    question: str


@app.post("/api/org/teach/ask")
def org_teach_ask(request: Request, body: TeachAskIn):
    """The teach agent answers questions about the org's own
    knowledge — 'do you have my address?' — instead of treating
    every chat line as source material."""
    u = _require_org(request)
    slug = u["org_slug"]
    hits = get_store(slug).search(body.question, k=2)
    return {"hits": [{"text_am": h.text_am, "text_en": h.text_en,
                      "id": h.id} for h in hits],
            "missing": _missing(slug, body.question)}


@app.get("/api/tickets")
def ticket_list(request: Request, status: str = "open"):
    u = _require_org(request)
    return tickets.list_tickets(u["org_slug"], status)


class ResolveIn(BaseModel):
    answer: str
    answered_by: str = "staff"
    add_to_knowledge: bool = False


@app.post("/api/tickets/{ticket_id}/resolve")
def ticket_resolve(request: Request, ticket_id: int, body: ResolveIn):
    u = _require_org(request)
    t = tickets.resolve(ticket_id, body.answer,
                        body.answered_by or u["phone"])
    if not t:
        return {"ok": False, "error": "ticket not found"}
    if body.add_to_knowledge:
        store.add_fact(t["biz"], {
            "id": f"ticket-{ticket_id}", "category": "answered",
            "text_am": f"{t['question']} — {body.answer}",
            "text_en": f"{t['question']} — {body.answer}"}, "ticket")
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": llm.up()}
