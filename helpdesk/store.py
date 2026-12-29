"""Multi-tenant store — sqlite-backed orgs, users, sessions, FAQs.

Replaces the JSON-file knowledge layer as the source of truth: each
organization signs up, registers, and teaches its own agent. JSON
files remain as seed/import format only (build_* scripts still emit
them). Same conventions as TribalPilot: code persists, no ORM.
"""
from __future__ import annotations

import hashlib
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
        c.execute("""CREATE TABLE IF NOT EXISTS faqs (
            id TEXT, org_slug TEXT, category TEXT,
            q_am TEXT, a_am TEXT, q_en TEXT, a_en TEXT,
            updated REAL, PRIMARY KEY (id, org_slug))""")
        try:
            c.execute("ALTER TABLE faqs ADD COLUMN "
                      "source TEXT DEFAULT 'manual'")
        except sqlite3.OperationalError:
            pass
        try:
            c.execute("ALTER TABLE faqs ADD COLUMN emb BLOB")
        except sqlite3.OperationalError:
            pass
        c.execute("""CREATE TABLE IF NOT EXISTS faq_version (
            org_slug TEXT PRIMARY KEY, v INTEGER)""")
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


def create_org(slug: str, name: str) -> bool:
    slug = slug.strip().lower()
    if not _SLUG.match(slug):
        return False
    with _conn() as c:
        try:
            c.execute("INSERT INTO orgs (slug,name,created_at)"
                      " VALUES (?,?,?)",
                      (slug, name, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False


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


# ---------- FAQs ----------

def faq_rows(org_slug: str) -> list[dict]:
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT id,category,q_am,a_am,q_en,a_en,source,emb FROM faqs"
            " WHERE org_slug=? ORDER BY id", (org_slug,)).fetchall()]


def faq_text(f: dict) -> str:
    return " | ".join(t for t in
                      (f.get("q_en"), f.get("q_am"),
                       f.get("a_en"), f.get("a_am"),
                       f.get("category")) if t)


def backfill_embeddings(org_slug: str) -> int:
    """Embed faqs lacking a vector — runs once per org after upgrade,
    then only when a row's emb is missing (e.g. old restore)."""
    from .agent import embed as _emb
    with _conn() as c:
        rows = c.execute("SELECT id,category,q_am,a_am,q_en,a_en FROM faqs"
                         " WHERE org_slug=? AND emb IS NULL",
                         (org_slug,)).fetchall()
    done = 0
    for r in rows:
        vec = _emb.embed(faq_text(dict(zip(
            ("id", "category", "q_am", "a_am", "q_en", "a_en"), r))))
        if vec is None:
            break
        with _conn() as c:
            c.execute("UPDATE faqs SET emb=? WHERE id=? AND org_slug=?",
                      (_emb.pack(vec), r[0], org_slug))
        done += 1
    return done


def faq_version(org_slug: str) -> int:
    with _conn() as c:
        r = c.execute(
            "SELECT v FROM faq_version WHERE org_slug=?",
            (org_slug,)).fetchone()
        return r[0] if r else 0


def _bump(c, org_slug: str) -> None:
    c.execute("INSERT INTO faq_version VALUES (?,1) "
              "ON CONFLICT(org_slug) DO UPDATE SET v=v+1", (org_slug,))


def add_faq(org_slug: str, faq: dict, source: str = "manual") -> str:
    fid = faq.get("id") or f"f-{secrets.token_hex(4)}"
    from .agent import embed as _emb
    vec = _emb.embed(faq_text(faq))
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO faqs (id,org_slug,category,q_am,a_am,"
            "q_en,a_en,updated,source,emb) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (fid, org_slug, faq.get("category", ""),
             faq.get("q_am", ""), faq.get("a_am", ""),
             faq.get("q_en", ""), faq.get("a_en", ""), time.time(),
             source, _emb.pack(vec) if vec else None))
        _bump(c, org_slug)
    return fid


def delete_faq(org_slug: str, faq_id: str) -> bool:
    with _conn() as c:
        n = c.execute("DELETE FROM faqs WHERE org_slug=? AND id=?",
                      (org_slug, faq_id)).rowcount
        if n:
            _bump(c, org_slug)
        return bool(n)
