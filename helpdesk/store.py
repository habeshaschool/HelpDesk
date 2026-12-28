"""Multi-tenant store — sqlite-backed orgs, users, sessions, FAQs.

Replaces the JSON-file knowledge layer as the source of truth: each
organization signs up, registers, and teaches its own agent. JSON
files remain as seed/import format only (build_* scripts still emit
them). Same conventions as TribalPilot: code persists, no ORM.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path

from . import config

BIZ_DIR = config.ROOT / "helpdesk" / "data" / "biz"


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
            email TEXT UNIQUE, pw_hash TEXT, org_slug TEXT,
            role TEXT DEFAULT 'owner', created_at REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, user_id INTEGER,
            created_at REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS faqs (
            id TEXT, org_slug TEXT, category TEXT,
            q_am TEXT, a_am TEXT, q_en TEXT, a_en TEXT,
            updated REAL, PRIMARY KEY (id, org_slug))""")
        c.execute("""CREATE TABLE IF NOT EXISTS faq_version (
            org_slug TEXT PRIMARY KEY, v INTEGER)""")
    _seed()


def _seed() -> None:
    """One-time import: JSON files → orgs + faqs. Skipped once the
    orgs table is non-empty."""
    with _conn() as c:
        if c.execute("SELECT COUNT(*) FROM orgs").fetchone()[0]:
            return
        seeds = [("default", "Default", config.FAQ_JSON)] + [
            (p.stem, p.stem, p) for p in BIZ_DIR.glob("*.json")]
        for slug, name, path in seeds:
            if not path.exists():
                continue
            c.execute("INSERT INTO orgs VALUES (?,?,?)",
                      (slug, name, time.time()))
            for row in json.loads(path.read_text(encoding="utf-8")):
                c.execute(
                    "INSERT INTO faqs VALUES (?,?,?,?,?,?,?,?)",
                    (row["id"], slug, row.get("category", ""),
                     row.get("q_am", ""), row.get("a_am", ""),
                     row.get("q_en", ""), row.get("a_en", ""),
                     time.time()))


# ---------- orgs ----------

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


def create_org(slug: str, name: str) -> bool:
    slug = slug.strip().lower()
    if not _SLUG.match(slug):
        return False
    with _conn() as c:
        try:
            c.execute("INSERT INTO orgs VALUES (?,?,?)",
                      (slug, name, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False


def orgs() -> list[str]:
    with _conn() as c:
        return [r[0] for r in c.execute(
            "SELECT slug FROM orgs ORDER BY slug").fetchall()]


# ---------- users / sessions ----------

def _hash(pw: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", pw.encode(), b"helpdesk", 100_000).hex()


def signup(email: str, password: str, org_slug: str | None,
           role: str = "owner") -> dict | None:
    with _conn() as c:
        try:
            cur = c.execute(
                "INSERT INTO users (email,pw_hash,org_slug,role,created_at)"
                " VALUES (?,?,?,?,?)",
                (email.strip().lower(), _hash(password), org_slug,
                 role, time.time()))
        except sqlite3.IntegrityError:
            return None
        return {"id": cur.lastrowid, "email": email.strip().lower(),
                "org_slug": org_slug, "role": role}


def login(email: str, password: str) -> str | None:
    with _conn() as c:
        r = c.execute(
            "SELECT id, pw_hash FROM users WHERE email=?",
            (email.strip().lower(),)).fetchone()
        if not r or not secrets.compare_digest(r["pw_hash"],
                                               _hash(password)):
            return None
        token = secrets.token_hex(24)
        c.execute("INSERT INTO sessions VALUES (?,?,?)",
                  (token, r["id"], time.time()))
        return token


def user_for(token: str | None) -> dict | None:
    if not token:
        return None
    with _conn() as c:
        r = c.execute(
            "SELECT u.id, u.email, u.org_slug, u.role FROM sessions s"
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
            "SELECT id,category,q_am,a_am,q_en,a_en FROM faqs"
            " WHERE org_slug=? ORDER BY id", (org_slug,)).fetchall()]


def faq_version(org_slug: str) -> int:
    with _conn() as c:
        r = c.execute(
            "SELECT v FROM faq_version WHERE org_slug=?",
            (org_slug,)).fetchone()
        return r[0] if r else 0


def _bump(c, org_slug: str) -> None:
    c.execute("INSERT INTO faq_version VALUES (?,1) "
              "ON CONFLICT(org_slug) DO UPDATE SET v=v+1", (org_slug,))


def add_faq(org_slug: str, faq: dict) -> str:
    fid = faq.get("id") or f"f-{secrets.token_hex(4)}"
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO faqs VALUES (?,?,?,?,?,?,?,?)",
                  (fid, org_slug, faq.get("category", ""),
                   faq.get("q_am", ""), faq.get("a_am", ""),
                   faq.get("q_en", ""), faq.get("a_en", ""), time.time()))
        _bump(c, org_slug)
    return fid


def delete_faq(org_slug: str, faq_id: str) -> bool:
    with _conn() as c:
        n = c.execute("DELETE FROM faqs WHERE org_slug=? AND id=?",
                      (org_slug, faq_id)).rowcount
        if n:
            _bump(c, org_slug)
        return bool(n)
