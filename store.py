"""SQLite store — no ORM, plain SQL. One place for every table."""
import hashlib
import secrets
import sqlite3
import time

import config


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    return c


# one table per service — management reads each kind on its own.
# core columns shared; the extra columns are what make that kind
# different. New service = a new entry here + a CREATE TABLE.
_KIND_CORE = """
    id INTEGER PRIMARY KEY, title TEXT, description TEXT,
    area TEXT, price TEXT, contact TEXT,
    user_id INTEGER, created REAL, expires REAL,
    active INTEGER DEFAULT 1"""

KIND_TABLES = {
    "house_rent": "house_rent",   # + bedrooms
    "house_sell": "house_sell",   # + bedrooms
    "car_rent":   "car_rent",     # + make model year
    "car_sell":   "car_sell",     # + make model year mileage
}

_KIND_EXTRA = {
    "house_rent": ", bedrooms TEXT",
    "house_sell": ", bedrooms TEXT",
    "car_rent":   ", make TEXT, model TEXT, year TEXT",
    "car_sell":   ", make TEXT, model TEXT, year TEXT, mileage TEXT",
}


def init() -> None:
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, phone TEXT, email TEXT,
            pw_hash TEXT, created REAL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, user_id INTEGER, created REAL)""")
        for kind, table in KIND_TABLES.items():
            c.execute(f"CREATE TABLE IF NOT EXISTS {table} "
                      f"({_KIND_CORE}{_KIND_EXTRA[kind]})")
        c.execute("""CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY, value TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tg_links (
            chat_id TEXT PRIMARY KEY, user_id INTEGER,
            created REAL)""")


# ---------- users / sessions ----------

def _hash(pw: str, salt: str) -> str:
    return hashlib.sha256((salt + pw).encode()).hexdigest()


def create_user(phone: str = "", email: str = "",
                password: str = "") -> int | None:
    """Signup — at least a phone or an email + password. Returns the
    new user id, or None on duplicate/missing."""
    phone, email = phone.strip(), email.strip().lower()
    if not password or not (phone or email):
        return None
    salt = secrets.token_hex(8)
    with _conn() as c:
        if phone and c.execute("SELECT 1 FROM users WHERE phone=?",
                               (phone,)).fetchone():
            return None
        if email and c.execute("SELECT 1 FROM users WHERE email=?",
                               (email,)).fetchone():
            return None
        cur = c.execute(
            "INSERT INTO users (phone,email,pw_hash,created) "
            "VALUES (?,?,?,?)",
            (phone, email, salt + "$" + _hash(password, salt),
             time.time()))
        return cur.lastrowid


def check_login(ident: str, password: str) -> int | None:
    """ident = the phone or email they type. Returns user id or None.
    Tries every matching row — an ident could collide across the
    phone column of one user and the email column of another."""
    with _conn() as c:
        rows = c.execute("SELECT * FROM users WHERE phone=? OR email=?",
                         (ident.strip(),
                          ident.strip().lower())).fetchall()
    for r in rows:
        if "$" not in (r["pw_hash"] or ""):
            continue
        salt, h = r["pw_hash"].split("$", 1)
        if _hash(password, salt) == h:
            return r["id"]
    return None


def issue_session(user_id: int) -> str:
    tok = secrets.token_hex(16)
    with _conn() as c:
        c.execute("INSERT INTO sessions VALUES (?,?,?)",
                  (tok, user_id, time.time()))
    return tok


def user_for(token: str | None) -> dict | None:
    if not token:
        return None
    with _conn() as c:
        r = c.execute(
            "SELECT u.* FROM users u JOIN sessions s ON s.user_id=u.id "
            "WHERE s.token=?", (token,)).fetchone()
    if not r:
        return None
    u = dict(r)
    u.pop("pw_hash", None)          # never hand the hash out
    return u


def drop_session(token: str) -> None:
    with _conn() as c:
        c.execute("DELETE FROM sessions WHERE token=?", (token,))


def tg_link(chat_id: str, user_id: int) -> None:
    """Bind a telegram chat to an app user — 'login' for the bot."""
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO tg_links VALUES (?,?,?)",
                  (chat_id, user_id, time.time()))


def tg_user(chat_id: str) -> dict | None:
    with _conn() as c:
        r = c.execute(
            "SELECT u.* FROM users u JOIN tg_links t "
            "ON t.user_id=u.id WHERE t.chat_id=?", (chat_id,)).fetchone()
    if not r:
        return None
    u = dict(r)
    u.pop("pw_hash", None)
    return u


def get_setting(key: str, default: str = "") -> str:
    with _conn() as c:
        r = c.execute("SELECT value FROM settings WHERE key=?",
                      (key,)).fetchone()
    return r["value"] if r else default


def set_setting(key: str, value: str) -> None:
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES (?,?)",
                  (key, value))


def clean_expired() -> int:
    """Delete listings past their expiry — sqlite has no TTL."""
    n = 0
    with _conn() as c:
        for table in KIND_TABLES.values():
            n += c.execute(f"DELETE FROM {table} WHERE expires>0 "
                           "AND expires<?", (time.time(),)).rowcount
    return n


def insert_listing(kind: str, fields: dict) -> int:
    """Insert into the kind's table; columns come from our schema,
    never user input. Returns the new row id."""
    if kind not in KIND_TABLES:
        raise ValueError(f"unknown listing kind: {kind}")
    cols = [f.strip().split()[0] for f in
            (_KIND_CORE + _KIND_EXTRA[kind]).split(",")[1:]]
    cols = [c for c in cols if c != "active"]   # DEFAULT 1 handles it
    vals = [fields.get(col, "") for col in cols]
    with _conn() as c:
        cur = c.execute(
            f"INSERT INTO {KIND_TABLES[kind]} "
            f"({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            vals)
        return cur.lastrowid


def search(kind: str, area: str = "", bedrooms: str = "",
           make: str = "", model: str = "", limit: int = 10) -> list[dict]:
    """Public search — active, unexpired rows only, newest first.
    Filters are substring matches against our own column names."""
    if kind not in KIND_TABLES:
        raise ValueError(f"unknown listing kind: {kind}")
    q = (f"SELECT * FROM {KIND_TABLES[kind]} WHERE active=1 "
         "AND (expires=0 OR expires>?)")
    args: list = [time.time()]
    # spaces mean nothing in place names — "bahir dar" must match
    # a row stored as "bahridar" (and vice versa)
    for col, val in (("area", area), ("bedrooms", bedrooms),
                     ("make", make), ("model", model)):
        if val and col in _KIND_CORE + _KIND_EXTRA[kind]:
            q += (f" AND REPLACE(LOWER({col}),' ','') "
                  "LIKE ?")
            args.append(f"%{val.lower().replace(' ', '')}%")
    args.append(limit)
    with _conn() as c:
        return [dict(r) for r in c.execute(
            q + " ORDER BY created DESC LIMIT ?", args)]


def listings(kind: str, active_only: bool = True) -> list[dict]:
    if kind not in KIND_TABLES:
        raise ValueError(f"unknown listing kind: {kind}")
    q = f"SELECT * FROM {KIND_TABLES[kind]}"
    if active_only:
        q += " WHERE active=1"
    with _conn() as c:
        return [dict(r) for r in
                c.execute(q + " ORDER BY created DESC")]
