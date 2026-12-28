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

from . import agent, config, llm, sms, store, stt, tickets, tts
from .knowledge import get_store, pick_tenant
from .notify import notify_ticket
from pathlib import Path

log = logging.getLogger(__name__)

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
    phone: str
    password: str
    confirm: str | None = None    # signup: password confirmation


class VerifyIn(BaseModel):
    phone: str
    code: str | None = None       # None → resend flow


class OrgIn(BaseModel):
    name: str
    slug: str | None = None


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
    if not store.create_org(slug, body.name):
        raise HTTPException(400, "invalid org name — use letters, "
                             "numbers, hyphens")
    store.set_user_org(u["id"], slug)
    return {"ok": True, "org_slug": slug}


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
        agent.answer, body.message, store, _history(body.session))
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
        agent.answer, heard["text"], store, _history(session))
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
    u = _require_org(request)
    return store.faq_rows(u["org_slug"])


@app.post("/api/org/faqs")
def org_faq_add(request: Request, body: FaqIn):
    u = _require_org(request)
    fid = store.add_faq(u["org_slug"], body.model_dump())
    return {"ok": True, "id": fid}


@app.put("/api/org/faqs/{faq_id}")
def org_faq_update(request: Request, faq_id: str, body: FaqIn):
    u = _require_org(request)
    d = body.model_dump()
    d["id"] = faq_id                    # INSERT OR REPLACE on same id
    store.add_faq(u["org_slug"], d, "manual")
    return {"ok": True, "id": faq_id}


@app.delete("/api/org/faqs/{faq_id}")
def org_faq_del(request: Request, faq_id: str):
    u = _require_org(request)
    return {"ok": store.delete_faq(u["org_slug"], faq_id)}


# --- teach: paste/upload content → staged draft FAQs → apply --------

_TEACH_SYS = (
    "You extract FAQ entries from a business document for a bilingual "
    "Amharic/English helpdesk. Output ONLY a JSON object "
    "{\"faqs\":[{\"q_am\":\"\",\"a_am\":\"\",\"q_en\":\"\","
    "\"a_en\":\"\",\"category\":\"\"}]}. Write each answer in BOTH "
    "languages (translate if the source has one). One entry per "
    "DISTINCT fact — never repeat. Max 15 entries, concise answers. "
    "NEVER invent an answer the document doesn't contain — better "
    "fewer true entries than invented ones.")

# essential-info checklist — probed deterministically against the
# document + the org's profile + its existing FAQs. Whatever isn't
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
    FAQs — lowercased for checklist probing."""
    parts = [extra]
    parts += [f"{r['q_am']} {r['a_am']} {r['q_en']} {r['a_en']}"
              for r in store.faq_rows(slug)]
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
    """Fact-preserving fallback: make one staged FAQ per substantive
    source line, answer copied verbatim so a weak LLM can't invent."""
    from .detect import detect_lang
    out = []
    for line in re.split(r"\r?\n", text):
        s = " ".join(line.strip().split())
        if len(s) < 12:
            continue
        if detect_lang(s) == "am":
            out.append({"category": "line-fact", "q_am":
                        "ስለዚህ መረጃ ምን ይነግረኛል?", "a_am": s,
                        "q_en": "", "a_en": ""})
        else:
            out.append({"category": "line-fact", "q_am": "",
                        "a_am": "", "q_en":
                        "What does the document say about: " + s[:90] + "?",
                        "a_en": s})
        if len(out) >= 15:
            break
    return out


class TeachIn(BaseModel):
    text: str


def _parse_faqs(raw: str) -> list[dict]:
    rows = []
    try:                                     # clean JSON of any shape
        obj = json.loads(raw)
        if isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict):
            rows = obj.get("faqs") or ([obj] if "q_am" in obj
                                       or "q_en" in obj else [])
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
        q = (r.get("q_en") or r.get("q_am") or "").strip()
        if not q or q.lower() in seen:
            continue                     # dedupe — small models loop
        seen.add(q.lower())
        row = {"category": str(r.get("category", "")),
               "q_am": str(r.get("q_am", "")),
               "a_am": str(r.get("a_am", "")),
               "q_en": str(r.get("q_en", "")),
               "a_en": str(r.get("a_en", ""))}
        # junk guard: model echoing the question as its own answer,
        # or emitting a question with no answer at all
        if not (row["a_am"] or row["a_en"]) or \
                row["a_en"].strip().rstrip("?").lower() == \
                row["q_en"].strip().rstrip("?").lower():
            continue
        out.append(row)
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
            out.append({"category": "faq", "q_am": "", "a_am": "",
                        "q_en": m.group(1).strip(), "a_en": a})
        if len(out) >= 15:
            break
    return out


def _answer_tokens(s: str) -> frozenset:
    return frozenset(t for t in re.findall(r"\w+", s.lower())
                     if len(t) > 3)


def _degenerate(rows: list[dict]) -> bool:
    """True when rows parrot each other — the classic small-model
    collapse ('አንድ አምጥታ አማካይ አስተዋሕዶ' repeated across entries)."""
    sets = [_answer_tokens(f"{r['a_am']} {r['a_en']}") for r in rows]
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


_TRANS_SYS = (
    "Translate each Q&A pair. Output ONLY JSON "
    "{\"faqs\":[{\"q\":\"\",\"a\":\"\"}]} — same count, same "
    "order. Keep the facts exact; add nothing, remove nothing.")


def _fill_side(rows: list[dict], src_l: str, dst_l: str,
               model: str, dst_name: str) -> None:
    """Translate rows that have the src side but lack the dst side."""
    need = [r for r in rows
            if (r[f"q_{src_l}"] or r[f"a_{src_l}"])
            and not (r[f"q_{dst_l}"] or r[f"a_{dst_l}"])]
    if not need:
        return
    src = [{"q": r[f"q_{src_l}"], "a": r[f"a_{src_l}"]} for r in need]
    try:
        raw = llm.chat([
            {"role": "system",
             "content": _TRANS_SYS + f" Translate into {dst_name}."},
            {"role": "user",
             "content": json.dumps(src, ensure_ascii=False)}],
            model=model, max_tokens=3200, json_mode=True)
        outs = (json.loads(raw).get("faqs")) or []
        for r, t in zip(need, outs):
            if isinstance(t, dict):
                r[f"q_{dst_l}"] = r[f"q_{dst_l}"] or str(t.get("q", ""))
                r[f"a_{dst_l}"] = r[f"a_{dst_l}"] or str(t.get("a", ""))
    except Exception:
        log.exception("draft %s translation failed — rows stay %s-only",
                      dst_l, src_l)


def _translate_rows(rows: list[dict]) -> list[dict]:
    """Every draft ends bilingual: fill q_am/a_am from EN via the AM
    model (translates reliably), and q_en/a_en from AM via the EN model.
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
        rows = _parse_faqs(raw)
        if _degenerate(rows):            # model collapsed — don't
            rows = []                    # stage parroted nonsense
    if len(rows) < 3:
        rows += _line_facts(text)
    rows = _translate_rows(rows)
    return {"staged": rows[:20], "missing": _missing(slug, text)}


@app.post("/api/org/teach")
def org_teach(request: Request, body: TeachIn):
    """Draft FAQs from pasted text — staged, nothing saved until
    the owner applies via /api/org/faqs/bulk."""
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


class BulkFaqIn(BaseModel):
    faqs: list[FaqIn]
    source: str = "teach"


@app.post("/api/org/faqs/bulk")
def org_faqs_bulk(request: Request, body: BulkFaqIn):
    u = _require_org(request)
    slug = u["org_slug"]
    existing = {(r["q_en"] or r["q_am"]).strip().lower()
                for r in store.faq_rows(slug)}
    ids, dupes = [], 0
    for f in body.faqs:
        d = f.model_dump()
        key = (d.get("q_en") or d.get("q_am") or "").strip().lower()
        if key and key in existing:
            dupes += 1
            continue
        existing.add(key)
        ids.append(store.add_faq(slug, d, body.source))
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
    return {"hits": [{"q_am": h.q_am, "a_am": h.a_am,
                      "q_en": h.q_en, "a_en": h.a_en} for h in hits],
            "missing": _missing(slug, body.question)}


@app.get("/api/tickets")
def ticket_list(request: Request, status: str = "open"):
    u = _require_org(request)
    return tickets.list_tickets(u["org_slug"], status)


class ResolveIn(BaseModel):
    answer: str
    answered_by: str = "staff"
    add_to_faq: bool = False


@app.post("/api/tickets/{ticket_id}/resolve")
def ticket_resolve(request: Request, ticket_id: int, body: ResolveIn):
    u = _require_org(request)
    t = tickets.resolve(ticket_id, body.answer,
                        body.answered_by or u["phone"])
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
