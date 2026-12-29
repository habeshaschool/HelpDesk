"""Multi-tenant store — sqlite-backed orgs, users, sessions, FAQs.

Replaces the JSON-file knowledge layer as the source of truth: each
organization signs up, registers, and teaches its own agent. JSON
files remain as seed/import format only (build_* scripts still emit
them). Same conventions as TribalPilot: code persists, no ORM.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import secrets
import sqlite3
import time

from . import config



def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_FILE)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    config.DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS orgs (
            slug TEXT PRIMARY KEY, name TEXT, created_at REAL)""")
        # directory profile — the yellow-pages fields directory
        # intents answer from; emb = profile embedding for find_orgs
        for col in ("category", "phone", "area", "address",
                    "description", "hours", "url"):
            try:
                c.execute(f"ALTER TABLE orgs ADD COLUMN {col} "
                          "TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass
        try:
            c.execute("ALTER TABLE orgs ADD COLUMN emb BLOB")
        except sqlite3.OperationalError:
            pass
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            phone TEXT UNIQUE, pw_hash TEXT, org_slug TEXT,
            role TEXT DEFAULT 'owner', verified INTEGER DEFAULT 0,
            created_at REAL)""")
        c.execute("DROP TABLE IF EXISTS codes")   # ephemeral — recreate
        c.execute("""CREATE TABLE codes (
            phone TEXT PRIMARY KEY, code TEXT, expires REAL)""")
        # migrate legacy email-keyed schema forward
        try:
            c.execute("ALTER TABLE users ADD COLUMN "
                      "verified INTEGER DEFAULT 0")
            c.execute("UPDATE users SET verified=1")  # predate verification
        except sqlite3.OperationalError:
            pass
        try:
            c.execute("ALTER TABLE users ADD COLUMN phone TEXT")
        except sqlite3.OperationalError:
            pass
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS "
                  "idx_users_phone ON users(phone)")
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, user_id INTEGER,
            created_at REAL)""")
        # per-chat-session memory — survives restarts, unlike the
        # in-memory dicts it replaced
        c.execute("""CREATE TABLE IF NOT EXISTS chat_state (
            session TEXT PRIMARY KEY, history TEXT, focus TEXT,
            updated REAL)""")
        # knowledge = free facts per org (no Q&A shape) — the unit the
        # directory searches and the agent grounds answers in
        c.execute("""CREATE TABLE IF NOT EXISTS knowledge (
            id TEXT, org_slug TEXT, category TEXT,
            text_en TEXT, text_am TEXT, source TEXT DEFAULT 'manual',
            emb BLOB, updated REAL,
            PRIMARY KEY (id, org_slug))""")
        # one-shot migration — old faq rows fold q+a into text
        if c.execute("SELECT name FROM sqlite_master WHERE type='table'"
                     " AND name='faqs'").fetchone():
            c.execute("""INSERT OR IGNORE INTO knowledge
                (id,org_slug,category,text_en,text_am,source,emb,updated)
                SELECT id, org_slug, category,
                    TRIM(COALESCE(q_en,'') || char(10)
                         || COALESCE(a_en,'')),
                    TRIM(COALESCE(q_am,'') || char(10)
                         || COALESCE(a_am,'')),
                    COALESCE(source,'manual'), emb, COALESCE(updated,0)
                FROM faqs""")
            c.execute("DROP TABLE faqs")
        c.execute("""CREATE TABLE IF NOT EXISTS knowledge_version (
            org_slug TEXT PRIMARY KEY, v INTEGER)""")
        if c.execute("SELECT name FROM sqlite_master WHERE type='table'"
                     " AND name='faq_version'").fetchone():
            c.execute("INSERT OR IGNORE INTO knowledge_version "
                      "SELECT * FROM faq_version")
            c.execute("DROP TABLE faq_version")
    _seed()


def _seed() -> None:
    """Empty installs get only the 'default' org — every other org
    self-onboards through /org and teaches its agent from its own
    documents. No file-based knowledge remains."""
    with _conn() as c:
        c.execute("INSERT OR IGNORE INTO orgs (slug,name,created_at)"
                  " VALUES (?,?,?)", ("default", "Default", time.time()))


# ---------- orgs ----------

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


_ORG_FIELDS = ("name", "category", "phone", "area", "address",
               "description", "hours", "url")

_ORG_COLS = ("slug", "name", "category", "phone", "area", "address",
             "description", "hours", "url", "created_at")


def org_text(r: dict) -> str:
    """Profile text embedded for directory search — name + kind +
    description + place is what 'hospital near bole' must match."""
    return " ".join(str(r.get(k) or "") for k in
                    ("name", "category", "description", "area",
                     "address")).strip()


def _embed_org(slug: str, row: dict) -> None:
    from .agent import embed as _emb
    vec = _emb.embed(org_text(row))
    if vec is not None:
        with _conn() as c:
            c.execute("UPDATE orgs SET emb=? WHERE slug=?",
                      (_emb.pack(vec), slug))


def create_org(slug: str, name: str, **profile) -> bool:
    slug = slug.strip().lower()
    if not _SLUG.match(slug):
        return False
    prof = {k: str(profile.get(k) or "") for k in _ORG_FIELDS}
    with _conn() as c:
        try:
            c.execute(
                "INSERT INTO orgs (slug,name,created_at,"
                "category,phone,area,address,description,hours,url)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (slug, name, time.time(), prof["category"],
                 prof["phone"], prof["area"], prof["address"],
                 prof["description"], prof["hours"], prof["url"]))
        except sqlite3.IntegrityError:
            return False
    _embed_org(slug, {"name": name, **prof})
    return True


def update_org_profile(slug: str, fields: dict) -> bool:
    cols = {k: str(v) for k, v in fields.items()
            if k in _ORG_FIELDS and v is not None}
    if not cols:
        return False
    with _conn() as c:
        c.execute("UPDATE orgs SET "
                  + ", ".join(f"{k}=?" for k in cols) + " WHERE slug=?",
                  (*cols.values(), slug))
    row = org_profile(slug)
    if row:
        _embed_org(slug, row)
    return True


def org_profile(slug: str) -> dict | None:
    with _conn() as c:
        r = c.execute(
            "SELECT slug,name,category,phone,area,address,description,"
            "hours,url,created_at FROM orgs WHERE slug=?",
            (slug,)).fetchone()
    return dict(zip(_ORG_COLS, r)) if r else None


def org_rows() -> list[dict]:
    with _conn() as c:
        return [dict(zip((*_ORG_COLS, "emb"), r)) for r in c.execute(
            "SELECT slug,name,category,phone,area,address,description,"
            "hours,url,created_at,emb FROM orgs ORDER BY slug")]


def match_org(query: str) -> dict | None:
    """Does the question name a registered org? 'phone of quality
    board' vs slug 'quality-board' — normalize away separators."""
    q = re.sub(r"[\s_-]+", "", query.lower())
    if len(q) < 4:
        return None
    for r in org_rows():
        keys = (r["slug"].replace("-", "").replace("_", ""),
                re.sub(r"[\s_-]+", "", (r["name"] or "").lower()))
        if any(len(k) >= 4 and k in q for k in keys):
            return r
    return None



def orgs() -> list[str]:
    with _conn() as c:
        return [r[0] for r in c.execute(
            "SELECT slug FROM orgs ORDER BY slug").fetchall()]


def similar_orgs(name_or_slug: str, limit: int = 3) -> list[dict]:
    """Near-duplicate detector — catches typos like 'qualitibaord'
    vs 'qualitybaord' so users get told instead of minting a second
    org. difflib ratio on both slug and display name."""
    import difflib
    key = (name_or_slug or "").strip().lower()
    if not key:
        return []
    with _conn() as c:
        rows = c.execute("SELECT slug,name FROM orgs").fetchall()
    out = []
    for slug, name in rows:
        score = max(
            difflib.SequenceMatcher(None, key, slug).ratio(),
            difflib.SequenceMatcher(None, key,
                                    (name or "").lower()).ratio())
        if score >= 0.75:
            out.append({"slug": slug, "name": name,
                        "score": round(score, 2)})
    return sorted(out, key=lambda x: -x["score"])[:limit]



# ---------- users / sessions ----------

_PHONE = re.compile(r"^\+2519\d{8}$")


def norm_phone(raw: str) -> str:
    """Ethiopian mobile → +2519XXXXXXXX. Accepts 09.., 9.., 2519.., +2519.."""
    d = re.sub(r"\D", "", raw or "")
    if d.startswith("251"):
        d = d[3:]
    if d.startswith("0"):
        d = d[1:]
    return f"+251{d}"


def _hash(pw: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", pw.encode(), b"helpdesk", 100_000).hex()


def signup(phone: str, password: str) -> str | None | bool:
    """Create an unverified account keyed by business phone;
    returns a 6-digit SMS code, False on bad phone, None if taken."""
    phone = norm_phone(phone)
    if not _PHONE.match(phone):
        return False
    code = f"{secrets.randbelow(1_000_000):06d}"
    with _conn() as c:
        try:
            c.execute(
                "INSERT INTO users (phone,pw_hash,created_at) "
                "VALUES (?,?,?)",
                (phone, _hash(password), time.time()))
        except sqlite3.IntegrityError:
            return None
        c.execute("INSERT OR REPLACE INTO codes VALUES (?,?,?)",
                  (phone, code, time.time() + 900))  # 15 min
    return code


def verify(phone: str, code: str) -> bool:
    phone = norm_phone(phone)
    with _conn() as c:
        r = c.execute("SELECT code, expires FROM codes WHERE phone=?",
                      (phone,)).fetchone()
        if not r or r["code"] != code.strip() or time.time() > r["expires"]:
            return False
        c.execute("DELETE FROM codes WHERE phone=?", (phone,))
        c.execute("UPDATE users SET verified=1 WHERE phone=?", (phone,))
        return True


def login(phone: str, password: str) -> tuple[str | None, str]:
    """Returns (token, error). error: 'bad' | 'unverified' | ''."""
    with _conn() as c:
        r = c.execute(
            "SELECT id, pw_hash, verified FROM users WHERE phone=?",
            (norm_phone(phone),)).fetchone()
        if not r or not secrets.compare_digest(r["pw_hash"],
                                               _hash(password)):
            return None, "bad"
        if not r["verified"]:
            return None, "unverified"
        return issue_session(r["id"]), ""


def set_user_org(user_id: int, org_slug: str) -> None:
    with _conn() as c:
        c.execute("UPDATE users SET org_slug=?, role='owner' "
                  "WHERE id=?", (org_slug, user_id))


def issue_session(user_id: int) -> str:
    token = secrets.token_hex(24)
    with _conn() as c:
        c.execute("INSERT INTO sessions VALUES (?,?,?)",
                  (token, user_id, time.time()))
    return token


def session_for_phone(phone: str) -> str | None:
    with _conn() as c:
        r = c.execute("SELECT id FROM users WHERE phone=?",
                      (norm_phone(phone),)).fetchone()
        return issue_session(r["id"]) if r else None


def resend_code(phone: str) -> str | None:
    """Fresh code for an existing unverified account."""
    phone = norm_phone(phone)
    with _conn() as c:
        r = c.execute("SELECT verified FROM users WHERE phone=?",
                      (phone,)).fetchone()
        if not r or r["verified"]:
            return None
        code = f"{secrets.randbelow(1_000_000):06d}"
        c.execute("INSERT OR REPLACE INTO codes VALUES (?,?,?)",
                  (phone, code, time.time() + 900))
    return code


# ---------- chat session state ----------

def chat_state(session: str) -> dict:
    """Per-chat memory: the pinned focus org + recent turns. Persisted
    so a server restart doesn't drop the conversation's context."""
    with _conn() as c:
        r = c.execute("SELECT history, focus FROM chat_state "
                      "WHERE session=?", (session,)).fetchone()
    if not r:
        return {"history": [], "focus": ""}
    try:
        hist = json.loads(r["history"] or "[]")
    except Exception:
        hist = []
    return {"history": hist, "focus": r["focus"] or ""}


def chat_state_put(session: str, history: list, focus: str) -> None:
    with _conn() as c:
        c.execute("INSERT INTO chat_state VALUES (?,?,?,?) "
                  "ON CONFLICT(session) DO UPDATE SET "
                  "history=excluded.history, focus=excluded.focus, "
                  "updated=excluded.updated",
                  (session, json.dumps(history), focus, time.time()))


def user_for(token: str | None) -> dict | None:
    if not token:
        return None
    with _conn() as c:
        r = c.execute(
            "SELECT u.id, u.phone, u.org_slug, u.role FROM sessions s"
            " JOIN users u ON u.id=s.user_id WHERE s.token=?",
            (token,)).fetchone()
        return dict(r) if r else None


def logout(token: str) -> None:
    with _conn() as c:
        c.execute("DELETE FROM sessions WHERE token=?", (token,))


# ---------- knowledge (per-org facts) ----------

def knowledge_rows(org_slug: str, with_emb: bool = False) -> list[dict]:
    # emb stays out of the default view — raw vectors can't be
    # JSON-encoded for the API, and nobody reading rows needs them
    cols = "id,category,text_en,text_am,source" + \
        (",emb" if with_emb else "")
    with _conn() as c:
        return [dict(r) for r in c.execute(
            f"SELECT {cols} FROM knowledge"
            " WHERE org_slug=? ORDER BY id", (org_slug,)).fetchall()]


def knowledge_text(r: dict) -> str:
    return " | ".join(t for t in
                      (r.get("text_en"), r.get("text_am"),
                       r.get("category")) if t)


def backfill_embeddings(org_slug: str) -> int:
    """Embed rows lacking a vector — runs once per org after upgrade,
    then only when a row's emb is missing (e.g. old restore)."""
    from .agent import embed as _emb
    with _conn() as c:
        rows = c.execute("SELECT id,category,text_en,text_am FROM knowledge"
                         " WHERE org_slug=? AND emb IS NULL",
                         (org_slug,)).fetchall()
    done = 0
    for r in rows:
        vec = _emb.embed(knowledge_text(dict(zip(
            ("id", "category", "text_en", "text_am"), r))))
        if vec is None:
            break
        with _conn() as c:
            c.execute("UPDATE knowledge SET emb=? WHERE id=?"
                      " AND org_slug=?",
                      (_emb.pack(vec), r[0], org_slug))
        done += 1
    return done


def knowledge_version(org_slug: str) -> int:
    with _conn() as c:
        r = c.execute(
            "SELECT v FROM knowledge_version WHERE org_slug=?",
            (org_slug,)).fetchone()
        return r[0] if r else 0


def _bump(c, org_slug: str) -> None:
    c.execute("INSERT INTO knowledge_version VALUES (?,1) "
              "ON CONFLICT(org_slug) DO UPDATE SET v=v+1", (org_slug,))


def add_fact(org_slug: str, fact: dict, source: str = "manual") -> str:
    fid = fact.get("id") or f"f-{secrets.token_hex(4)}"
    from .agent import embed as _emb
    vec = _emb.embed(knowledge_text(fact))
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO knowledge (id,org_slug,category,"
            "text_en,text_am,source,emb,updated)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (fid, org_slug, fact.get("category", ""),
             fact.get("text_en", ""), fact.get("text_am", ""),
             source, _emb.pack(vec) if vec else None, time.time()))
        _bump(c, org_slug)
    return fid


def delete_fact(org_slug: str, fact_id: str) -> bool:
    with _conn() as c:
        n = c.execute("DELETE FROM knowledge WHERE org_slug=? AND id=?",
                      (org_slug, fact_id)).rowcount
        if n:
            _bump(c, org_slug)
        return bool(n)


# starter sector vocabulary — a query naming one of these is asking
# for a KIND of business; grows into the sectors table later
_SECTOR_HINTS = frozenset(
    "hotel lodge restaurant pharmacy clinic hospital school college "
    "university bank shop market cafe salon gym garage supermarket "
    "bakery mall cinema insurance law construction transport "
    "logistics factory lab dentist vet tailor hotel "
    "car auto vehicle apartment rental rentals house worker maid "
    "housemaid nanny consultant lawyer advisor freight truck farm "
    "produce doctor nurse medicine appointment "
    "ሆቴል ሆስፒታል ሬስቶራንት መድሃኒት ትምህርትቤት ባንክ".split())


def sector_terms(query: str) -> set:
    """Business-type words the query names ('hotel', 'pharmacy'…)."""
    toks = set(re.findall(r"[a-zA-Zሀ-፿]{3,}", query.lower()))
    return {t for t in toks
            if t in _SECTOR_HINTS or t.rstrip("s") in _SECTOR_HINTS}


# canonical sector groups — e5's cosine band can't tell 'house' from
# 'healthcare' (0.85+), so kind-of-business matching is vocabulary,
# not vectors. Seed of the future sectors table.
_SECTOR_CANON = {
    "hotel": "lodging", "lodge": "lodging",
    "restaurant": "food", "cafe": "food", "bakery": "food",
    "pharmacy": "health", "clinic": "health", "hospital": "health",
    "health": "health", "doctor": "health", "nurse": "health",
    "medicine": "health", "lab": "health", "dentist": "health",
    "vet": "health",
    "school": "education", "college": "education",
    "university": "education",
    "bank": "finance", "insurance": "finance",
    "shop": "retail", "market": "retail", "supermarket": "retail",
    "mall": "retail", "store": "retail",
    "car": "auto", "auto": "auto", "vehicle": "auto",
    "garage": "auto",
    "house": "housing", "rental": "housing", "rentals": "housing",
    "rent": "housing", "apartment": "housing",
    "worker": "labor", "workers": "labor", "maid": "labor",
    "housemaid": "labor", "nanny": "labor", "laborer": "labor",
    "consultant": "consulting", "lawyer": "consulting",
    "advisor": "consulting", "law": "consulting",
    "freight": "logistics", "truck": "logistics",
    "logistics": "logistics", "transport": "logistics",
    "farm": "agriculture", "produce": "agriculture",
    "crops": "agriculture",
    "gym": "fitness", "salon": "beauty",
    "cinema": "entertainment",
    "factory": "manufacturing", "construction": "construction",
    "appointment": "scheduling", "booking": "scheduling",
}


def _sector_groups(text: str) -> set:
    """Sector groups a text names — token exact/stem first, then
    prefix so 'healthcare' lands in 'health'."""
    groups = set()
    for t in re.findall(r"[a-zA-Z]{3,}", text.lower()):
        t0 = t.rstrip("s")
        if t in _SECTOR_CANON or t0 in _SECTOR_CANON:
            groups.add(_SECTOR_CANON.get(t, _SECTOR_CANON[t0]))
            continue
        for term, grp in _SECTOR_CANON.items():
            if len(term) >= 4 and t.startswith(term):
                groups.add(grp)
                break
    return groups


_CAT_VECS: dict = {}


def _cat_cos(qv, slug: str, cat: str) -> float:
    """Query↔category cosine — 'hotel…' vs 'clinic' is a semantic
    neighbor (passes), vs 'quality inspection' is not (fails)."""
    from .agent import embed as _emb
    if (slug, cat) not in _CAT_VECS:
        _CAT_VECS[(slug, cat)] = _emb.embed(cat) if cat else None
    v = _CAT_VECS[(slug, cat)]
    return _emb.cosine(qv, v) if v else 0.0


def _type_ok(sector_q: set, cat: str) -> bool:
    """Does a query sector word fit this org's category? 'hotels'
    must match 'hotel & spa' — substring or close fuzzy."""
    cat_toks = re.findall(r"[a-zA-Zሀ-፿]{3,}", cat)
    stems = {c.rstrip("s") for c in cat_toks}
    return any(
        t in cat_toks or t.rstrip("s") in stems
        or any(difflib.SequenceMatcher(None, t, c).ratio() >= 0.8
               for c in cat_toks)
        for t in sector_q)


def search_directory(query: str, limit: int = 6) -> list[dict]:
    """Cross-org semantic search — Gemini-style directory lookup.
    An org ranks by how well the query matches BOTH its profile
    (kind of business, where it is) and its knowledge chunks (what
    it actually offers — discounts, services, quality). Each hit
    carries the best-matching fact as a snippet."""
    from .agent import embed as _emb
    rows = [r for r in org_rows() if r["slug"] != "default"]
    if not rows:
        return []
    qv = _emb.embed(query, kind="query")
    qtoks = set(re.findall(r"[a-zA-Zሀ-፿]{3,}", query.lower()))
    sector_q = sector_terms(query)
    scored = []
    for r in rows:
        if not r.get("emb"):          # self-heal: embed on first miss
            _embed_org(r["slug"], r)
            with _conn() as c:
                e = c.execute("SELECT emb FROM orgs WHERE slug=?",
                              (r["slug"],)).fetchone()
                r["emb"] = e[0] if e else None
        p = (_emb.cosine(qv, _emb.unpack(r["emb"]))
             if qv and r.get("emb") else 0.0)
        # best knowledge hit inside this org — the 'why it matched'
        backfill_embeddings(r["slug"])
        best_k, snippet = 0.0, ""
        for k in knowledge_rows(r["slug"], with_emb=True):
            if qv and k.get("emb"):
                s = _emb.cosine(qv, _emb.unpack(k["emb"]))
                if s > best_k:
                    best_k = s
                    snippet = k["text_en"] or k["text_am"]
            else:
                t = (k["text_en"] or k["text_am"]).lower()
                hit = sum(1 for t_ in qtoks if t_ in t)
                if hit > best_k * 3:
                    best_k = min(hit / 3, 1.0)
                    snippet = k["text_en"] or k["text_am"]
        cat = (r["category"] or "").lower()
        target = " ".join(str(r[k] or "") for k in
                          ("name", "area", "address", "description")).lower()
        lex = sum(2.0 if t in cat else (1.0 if t in target else 0.0)
                  for t in qtoks)
        # profile carries the 'what kind/where', knowledge carries
        # the 'what they offer' — discount/quality questions need both
        # e5 packs everything into cosine ~0.74–0.93 — measured junk
        # sits ≤0.79, real matches ≥0.80 (same band as the knowledge
        # cut). Floor each component so a weak-but-positive cosine
        # can't masquerade as a match in either side.
        pc = p if p >= 0.80 else 0.0
        kc = best_k if best_k >= 0.80 else 0.0
        # sector conflict: 'hotel with discount in addis' — discount +
        # location may match, but a non-hotel org is the wrong KIND.
        # The rescue is at category level: measured junk ≤0.774
        # (pharmacy↔inspection), real neighbors ≥0.786 (hospital↔
        # clinic) — 0.78 is razor-thin, which is why this heuristic
        # only bridges until a real sectors table lands.
        if qv and sector_q and not _type_ok(sector_q, cat) \
                and not (_sector_groups(query) & _sector_groups(cat)) \
                and _cat_cos(qv, r["slug"], cat) < 0.78:
            continue
        score = pc * 4 + kc * 6 + lex
        # profile+lex alone ("inspection bole" → org with no facts)
        # tops ~7.5; junk scores 0 — the bar only needs to clear junk
        if score > (4.0 if qv else 0):
            scored.append({k: v for k, v in r.items() if k != "emb"}
                          | {"score": round(score, 3),
                             "snippet": snippet[:140]})
    return sorted(scored, key=lambda x: -x["score"])[:limit]
