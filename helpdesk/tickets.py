"""Escalation tickets — sqlite, per-tenant. When the agent can't
answer, the question lands here for a human; a staff answer can then
be promoted into the tenant's FAQ so the agent learns it."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from . import config

_cols = ("id", "biz", "question", "lang", "sources", "status",
         "answer", "created_at", "answered_at", "answered_by")


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_FILE)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    config.DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            biz TEXT, question TEXT, lang TEXT, sources TEXT,
            status TEXT DEFAULT 'open',
            answer TEXT, created_at REAL, answered_at REAL,
            answered_by TEXT)""")


def create(biz: str, question: str, lang: str, sources: list) -> int:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO tickets (biz,question,lang,sources,created_at) "
            "VALUES (?,?,?,?,?)",
            (biz, question, lang, json.dumps(sources), time.time()))
        return cur.lastrowid


def _rows(rows) -> list[dict]:
    out = []
    for r in rows:
        d = {k: r[k] for k in _cols}
        d["sources"] = json.loads(d["sources"] or "[]")
        out.append(d)
    return out


def list_tickets(biz: str | None = None, status: str = "open") -> list[dict]:
    q, args = "SELECT * FROM tickets WHERE status=?", [status]
    if biz and biz != "all":
        q += " AND biz=?"; args.append(biz)
    q += " ORDER BY created_at DESC"
    with _conn() as c:
        return _rows(c.execute(q, args).fetchall())


def resolve(ticket_id: int, answer: str, answered_by: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if not row:
            return None
        c.execute(
            "UPDATE tickets SET status='resolved', answer=?, "
            "answered_at=?, answered_by=? WHERE id=?",
            (answer, time.time(), answered_by, ticket_id))
        return _rows([row])[0]


def promote_to_faq(ticket: dict, answer: str, biz_faq_path: Path) -> None:
    """Turn a staff answer into a new FAQ entry for the tenant — the
    agent's flywheel. Missing translation is filled with the given
    text so retrieval tokens exist in the asked language."""
    faqs = json.loads(biz_faq_path.read_text(encoding="utf-8")) \
        if biz_faq_path.exists() else []
    faqs.append({
        "id": f"ticket-{ticket['id']}",
        "category": "answered",
        "q_am": ticket["question"],
        "a_am": answer,
        "q_en": ticket["question"],
        "a_en": answer,
    })
    biz_faq_path.write_text(
        json.dumps(faqs, ensure_ascii=False, indent=2), encoding="utf-8")
