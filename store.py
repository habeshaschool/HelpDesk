"""SQLite store — no ORM, plain SQL. One place for every table."""
import hashlib
import secrets
import sqlite3
import time

import config

try:
    import phonenumbers
except ImportError:
    phonenumbers = None     # phone normalization degrades to raw


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    return c


# one table per service — management reads each kind on its own.
# core columns shared; _KIND_EXTRA is where a kind's own columns
# go. New service = a new entry here + a CREATE TABLE.
_KIND_CORE = """
    id INTEGER PRIMARY KEY, title TEXT, description TEXT,
    area TEXT, city TEXT, region TEXT, country TEXT,
    price TEXT, currency TEXT, contact TEXT,
    user_id INTEGER, created REAL, expires REAL,
    active INTEGER DEFAULT 1"""

KIND_TABLES = {
    "house_rent": "house_rent",   # + bedrooms
    "house_sell": "house_sell",   # + bedrooms
}

_KIND_EXTRA = {
    "house_rent": ", bedrooms TEXT",
    "house_sell": ", bedrooms TEXT",
}


def _kind_cols(kind: str) -> list[str]:
    """Column names for a kind, parsed from the schema strings —
    used for inserts and for diffing old tables that need ALTERs."""
    return [f.strip().split()[0] for f in
            (_KIND_CORE + _KIND_EXTRA[kind]).split(",")[1:]]


def init() -> None:
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY, phone TEXT, email TEXT,
            pw_hash TEXT, created REAL)""")
        try:                       # existing dbs predate the flag
            c.execute("ALTER TABLE users ADD COLUMN "
                      "admin INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass
        c.execute("""CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY, user_id INTEGER, created REAL)""")
        for kind, table in KIND_TABLES.items():
            c.execute(f"CREATE TABLE IF NOT EXISTS {table} "
                      f"({_KIND_CORE}{_KIND_EXTRA[kind]})")
            # CREATE is a no-op on old dbs — diff the live schema
            # and ALTER in whatever _KIND_CORE added since
            have = {r[1] for r in c.execute(
                f"PRAGMA table_info({table})")}
            for col in _kind_cols(kind):
                if col not in have and col != "active":
                    c.execute(f"ALTER TABLE {table} ADD COLUMN "
                              f"{col} TEXT")
            c.execute(f"UPDATE {table} SET country=? "
                      "WHERE country IS NULL OR country=''",
                      (config.COUNTRY,))
            c.execute(f"UPDATE {table} SET currency=? "
                      "WHERE currency IS NULL OR currency=''",
                      (config.CURRENCY,))
        # same city name in two regions = real ambiguity — the
        # unique key must include region or the dup is swallowed
        old = c.execute("SELECT sql FROM sqlite_master WHERE "
                        "name='places'").fetchone()
        if old and "UNIQUE(norm, country, city)" in (old["sql"] or ""):
            c.execute("DROP TABLE places")
        c.execute("""CREATE TABLE IF NOT EXISTS places (
            norm TEXT, country TEXT, region TEXT, city TEXT,
            UNIQUE(norm, country, region, city))""")
        c.execute("""CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY, value TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tg_links (
            chat_id TEXT PRIMARY KEY, user_id INTEGER,
            created REAL)""")
        for dead in ("car_rent", "car_sell"):   # dropped kinds
            c.execute(f"DROP TABLE IF EXISTS {dead}")
    _seed_places()
    ensure_super()


# ---------- places (the geo truth table) ----------

# Amharic homophones — archaic/alternate letters people mix
# freely: ሐ/ኀ→ሀ, ሠ→ሰ, ጸ→ፀ, ቐ→ቀ, ጐ→ጎ, ኣ/ዐ/ዓ→አ
_ETH_EQUIV = str.maketrans("ሐኀሠጸቐጐኣዐዓ",
                           "ሀሀሰፀቀጎአአአ")


def _norm(s: str) -> str:
    return (s or "").translate(_ETH_EQUIV).lower() \
        .replace(" ", "").replace("-", "")


# (region, city, [aka…]) — Ethiopia only; a launched country gets
# its own seed. Sub-cities of Addis count as cities for matching.
_PLACES_ET = [
    ("Addis Ababa", "Addis Ababa",
     ["addis abeba", "finfinne", "aa", "sheger",
      "አዲስ አበባ", "አዲስ አቤባ", "ፊንፊኔ", "ሸገር"]),
    ("Addis Ababa", "Bole",
     ["bole medhanealem", "bole michael", "bole mikael",
      "haya hulet", "airport", "gerji", "ገርጂ",
      "ቦሌ", "ቦሌ ሚካኤል", "ሃያ ሁለት", "አይርፖርት"]),
    ("Addis Ababa", "Kirkos",
     ["mexico", "kazanchis", "wello sefer", "wollo sefer",
      "stadium", "ክርቆስ", "ሜክሲኮ", "ካዛንቺስ", "ወሎ ሰፈር",
      "ስታዲየም"]),
    ("Addis Ababa", "Yeka", ["megenagna", "megnagna",
                             "የካ", "መገናኛ"]),
    ("Addis Ababa", "Arada",
     ["piassa", "piazza", "arat kilo", "4 kilo",
      "sidist kilo", "6 kilo", "amest kilo", "5 kilo",
      "አራዳ", "ፒያሳ", "አራት ኪሎ", "ስድስት ኪሎ",
      "አምስት ኪሎ"]),
    ("Addis Ababa", "Lideta", ["ferensay", "ልደታ", "ፈረንሳይ"]),
    ("Addis Ababa", "Kolfe Keranio",
     ["kolfe", "kera", "bethel", "asko",
      "ኮልፌ", "ቄራ", "ቤተል", "አስኮ"]),
    ("Addis Ababa", "Nifas Silk-Lafto",
     ["nifas silk", "saris", "gofa", "lafto", "jemo", "lebu",
      "bisrate gebriel",
      "ንፋስ ስልክ", "ሳሪስ", "ጎፋ", "ላፍቶ", "ጀሞ", "ላቡ",
      "ብስራተ ገብርኤል"]),
    ("Addis Ababa", "Akaki Kaliti",
     ["akaki", "kality", "kaliti", "qality", "qaliti",
      "bole bulbula", "tuludimtu", "tulu dimtu",
      "አቃቂ", "ቃሊቲ", "ቦሌ ቡልቡላ", "ጱሉ ድምጡ"]),
    ("Addis Ababa", "Addis Ketema",
     ["merkato", "teklehaymanot",
      "አዲስ ከተማ", "መርካቶ", "ተክለሃይማኖት"]),
    ("Addis Ababa", "Gulele",
     ["shiromeda", "shiro meda", "entoto",
      "ጉለሌ", "ሽሮ ሜዳ", "እንጦጦ"]),
    ("Addis Ababa", "Lemi Kura",
     ["cmc", "ayat", "summit", "goro", "kura", "cmc michael",
      "ለሚ ኩራ", "አያት", "ሲኤምሲ", "ሳሚት", "ጎሮ", "ኩራ",
      "ሲኤምሲ ሚካኤል"]),
    ("Dire Dawa", "Dire Dawa", ["diredawa", "ድሬዳዋ"]),
    ("Oromia", "Adama", ["nazret", "nazareth",
                         "አዳማ", "ኣዳማ", "ናዝሬት"]),
    ("Oromia", "Bishoftu", ["debre zeit", "debrezeit",
                            "ቢሾፍቱ", "ደብረ ዘይት"]),
    ("Oromia", "Jimma", ["ጅማ", "ጂማ"]),
    ("Oromia", "Nekemte", ["nekempte", "ነቀምቴ", "ነቀምት"]),
    ("Oromia", "Shashamane", ["shashemene", "ሸሸመኔ"]),
    ("Oromia", "Ambo", ["አምቦ"]),
    ("Oromia", "Asella", ["asela", "አሰላ"]),
    ("Oromia", "Bale Robe", ["robe", "ሮቤ"]),
    ("Oromia", "Goba", ["ጎባ"]),
    ("Oromia", "Mojo", ["ሞጆ"]),
    ("Oromia", "Sebeta", ["ሰበታ"]),
    ("Oromia", "Burayu", ["ቡራዩ"]),
    ("Oromia", "Sululta", ["ሱሉልታ", "ሱልልታ"]),
    ("Oromia", "Holeta", ["holetta", "ሆለታ"]),
    ("Oromia", "Fiche", ["fitche", "ፍጬ"]),
    ("Oromia", "Metehara", ["matahara", "መተሃራ", "መተሀራ"]),
    ("Oromia", "Batu", ["ziway", "zeway", "ዝዋይ", "ዢዋይ"]),
    ("Oromia", "Dukem", ["ዱከም"]),
    ("Amhara", "Bahir Dar",
     ["bahirdar", "bahrdar", "bahar dar", "baher dar",
      "tis abay", "tisabay", "samera", "giyon", "gion",
      "shimbit", "tana",
      "ባህር ዳር", "ባሕር ዳር", "ቲስ አባይ", "ሳማራ", "ጅዮን",
      "ሽምቢት", "ታና"]),
    ("Amhara", "Gondar", ["gonder", "ጎንደር", "ጐንደር"]),
    ("Amhara", "Dessie", ["desie", "ደሴ", "ደሤ"]),
    ("Amhara", "Kombolcha", ["kembolcha", "ከምቦልቻ"]),
    ("Amhara", "Debre Birhan", ["ደብረ ብርሃን"]),
    ("Amhara", "Debre Markos", ["debremarkos", "ደብረ ማርቆስ"]),
    ("Amhara", "Debre Tabor", ["ደብረ ታቦር"]),
    ("Amhara", "Woldia", ["weldiya", "ወልድያ", "ወልዲያ"]),
    ("Amhara", "Injibara", ["እንጅባራ"]),
    ("Amhara", "Finote Selam", ["ፍኖተ ሰላም"]),
    ("Amhara", "Lalibela", ["ላሊበላ"]),
    ("Amhara", "Metema", ["metemma", "መተማ"]),
    ("Tigray", "Mekelle", ["mekele", "mek'ele", "meqele",
                           "መቀሌ", "መቐለ"]),
    ("Tigray", "Adigrat", ["አድግራት", "ኣድግራት"]),
    ("Tigray", "Axum", ["aksum", "አክሱም", "ኣክሱም"]),
    ("Tigray", "Shire", ["shire endaselassie", "indasilase",
                         "ሽረ", "ሽሬ"]),
    ("Tigray", "Alamata", ["አላማጣ"]),
    ("Tigray", "Humera", ["humer", "ሁመራ"]),
    ("Sidama", "Hawassa", ["awassa", "hawasa",
                           "አዋሳ", "ሐዋሳ", "ሀዋሳ"]),
    ("Sidama", "Yirgalem", ["ይርጋለም"]),
    ("South Ethiopia", "Arba Minch", ["arbaminch", "አርባ ምንጭ"]),
    ("South Ethiopia", "Dilla", ["ዲላ"]),
    ("South Ethiopia", "Sodo",
     ["wolaita sodo", "wolayta", "soddo",
      "ሶዶ", "ሦዶ", "ወላይታ ሶዶ", "ወላይታ"]),
    ("South Ethiopia", "Jinka", ["ጅንካ"]),
    ("South Ethiopia", "Konso", ["ኮንሶ"]),
    ("South Ethiopia", "Werabe", ["ወራቤ"]),
    ("Central Ethiopia", "Hosaena",
     ["hosaina", "hossana", "ሆሣዕና", "ሆሳእና"]),
    ("Central Ethiopia", "Butajira", ["ቡታጅራ"]),
    ("Central Ethiopia", "Wolkite", ["welkite", "ወልቂጤ"]),
    ("Central Ethiopia", "Durame", ["ዱራሜ"]),
    ("South West Ethiopia", "Mizan Teferi", ["mizan", "ሚዛን ተፈሪ"]),
    ("South West Ethiopia", "Tepi", ["ቴፒ"]),
    ("South West Ethiopia", "Bonga", ["ቦንጋ"]),
    ("Somali", "Jijiga", ["jigjiga", "ጅጅጋ", "ጅግጅጋ"]),
    ("Afar", "Semera", ["ሰመራ"]),
    ("Afar", "Awash", ["አዋሽ"]),
    ("Afar", "Asaita", ["assayta", "asayta", "አሳይታ"]),
    ("Afar", "Logiya", ["logia", "ሎጊያ"]),
    ("Afar", "Dubti", ["ዱብቲ"]),
    ("Benishangul-Gumuz", "Asosa", ["assosa", "አሶሳ"]),
    ("Gambela", "Gambela", ["gambella", "ጋምቤላ"]),
    ("Harari", "Harar", ["harer", "ሐረር", "ሀረር"]),
]


def _seed_places() -> None:
    """Idempotent — alternates are extra rows pointing at the same
    canonical city, so 'finfinne' resolves to Addis Ababa."""
    if config.COUNTRY != "ET":
        return                       # only ET seeded for now
    with _conn() as c:
        # places is derived data — rebuild so norm changes and
        # seed edits never leave stale rows behind
        c.execute("DELETE FROM places")
        for region, city, aka in _PLACES_ET:
            names = [city] + list(aka)
            for n in names:
                c.execute("INSERT OR IGNORE INTO places "
                          "VALUES (?,?,?,?)",
                          (_norm(n), "ET", region, city))


def resolve_place(name: str) -> list[dict]:
    """Name → [(country, region, city)] from the truth table.
    [] = unknown, 1 = resolved, >1 = ambiguous (ask which).
    Exact-norm first; then prefix containment so a truncated
    name ('ባህር' for 'ባህር ዳር', 'bahir' for 'Bahir Dar') still
    resolves — or returns >1 to ask when it's truly ambiguous."""
    n = _norm(name)
    if not n:
        return []
    with _conn() as c:
        rows = c.execute(
            "SELECT DISTINCT country, region, city FROM places "
            "WHERE norm=?", (n,)).fetchall()
        if not rows and len(n) >= 3:
            rows = c.execute(
                "SELECT DISTINCT country, region, city FROM "
                "places WHERE norm LIKE ? || '%' OR ? LIKE "
                "norm || '%'", (n, n)).fetchall()
    return [dict(r) for r in rows]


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


def update_password(user_id: int, password: str) -> None:
    """Rehash + store — caller verifies the old one first."""
    salt = secrets.token_hex(8)
    with _conn() as c:
        c.execute("UPDATE users SET pw_hash=? WHERE id=?",
                  (salt + "$" + _hash(password, salt), user_id))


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


def set_admin(user_id: int, flag: bool) -> None:
    with _conn() as c:
        c.execute("UPDATE users SET admin=? WHERE id=?",
                  (1 if flag else 0, user_id))


def is_super(u: dict) -> bool:
    """The one permanent admin — set via SUPER_ADMIN env."""
    return (u.get("email") or "").lower() == \
        config.SUPER_ADMIN.lower()


def ensure_super() -> None:
    """Boot-time guarantee: the super admin exists and holds
    admin. First boot creates the account with the env
    password — change it from /account after."""
    if not config.SUPER_ADMIN:
        return              # env explicitly blank → no super
    with _conn() as c:
        exists = c.execute("SELECT id FROM users WHERE email=?",
                           (config.SUPER_ADMIN.lower(),)).fetchone()
    if not exists:
        create_user(email=config.SUPER_ADMIN.lower(),
                    password=config.SUPER_ADMIN_PASSWORD)
    with _conn() as c:
        c.execute("UPDATE users SET admin=1 WHERE email=?",
                  (config.SUPER_ADMIN.lower(),))


def live_counts() -> dict:
    """Active unexpired rows per kind, this country — admin dash."""
    now = time.time()
    with _conn() as c:
        return {k: c.execute(
            f"SELECT COUNT(*) n FROM {t} WHERE active=1 AND "
            "(country=? OR country='') AND (expires=0 OR expires>?)",
            (config.COUNTRY, now)).fetchone()["n"]
            for k, t in KIND_TABLES.items()}


def admin_count() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) n FROM users "
                         "WHERE admin=1").fetchone()["n"]


def list_users() -> list[dict]:
    """id/contact/admin only — pw_hash never leaves the store."""
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT id, phone, email, admin, created FROM users "
            "ORDER BY id")]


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


def user_by_phone(phone: str) -> int | None:
    """Telegram-verified phone → user id. Normalizes both sides so
    a '0911…' website signup still matches the '+251…' telegram
    sends."""
    want = norm_phone(phone)
    if not want:
        return None
    with _conn() as c:
        rows = c.execute("SELECT id, phone FROM users").fetchall()
    for r in rows:
        if r["phone"] and norm_phone(r["phone"]) == want:
            return r["id"]
    return None


def create_tg_user(phone: str) -> int | None:
    """Auto-account for a telegram poster — no password; '!tg'
    can never match check_login's salt$hash, so the row stays
    telegram-only until update_password upgrades it."""
    uid = user_by_phone(phone)
    if uid:
        return uid
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO users (phone,email,pw_hash,created) "
            "VALUES (?,?,?,?)",
            (norm_phone(phone), "", "!tg", time.time()))
        return cur.lastrowid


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
    cols = [c for c in _kind_cols(kind)
            if c != "active"]        # DEFAULT 1 handles it
    # every row belongs to a country and currency — default to
    # this deployment's scope when the caller didn't set them
    fields = {**fields,
              "country": fields.get("country") or config.COUNTRY,
              "currency": fields.get("currency") or
              config.CURRENCY}
    vals = [fields.get(col, "") for col in cols]
    with _conn() as c:
        cur = c.execute(
            f"INSERT INTO {KIND_TABLES[kind]} "
            f"({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            vals)
        return cur.lastrowid


def norm_phone(raw: str, region: str = "") -> str:
    """Phone → E.164 when it parses ('0911223344'+ET →
    '+251911223344'). Anything unparseable — a telegram handle,
    an email, a foreign number — passes through untouched;
    posting shouldn't fail on a weird contact."""
    s = (raw or "").strip()
    if not s or phonenumbers is None:
        return s
    try:
        n = phonenumbers.parse(s, region or config.COUNTRY)
        if phonenumbers.is_valid_number(n):
            return phonenumbers.format_number(
                n, phonenumbers.PhoneNumberFormat.E164)
    except phonenumbers.NumberParseException:
        pass
    return s


def search(kind: str, area: str = "", bedrooms: str = "",
           limit: int = 10, city: str = "", region: str = "",
           country: str = "") -> list[dict]:
    """Public search — active, unexpired rows only, newest first.
    Filters are substring matches against our own column names.
    `city` sweeps `area` and `region` too — legacy rows stored
    the city in `area`, and a regional capital ('Addis Ababa')
    covers rows posted in its sub-cities (Bole, CMC…)."""
    if kind not in KIND_TABLES:
        raise ValueError(f"unknown listing kind: {kind}")
    q = (f"SELECT * FROM {KIND_TABLES[kind]} WHERE active=1 "
         "AND (expires=0 OR expires>?)")
    args: list = [time.time()]
    # spaces mean nothing in place names — "bahir dar" must match
    # a row stored as "bahridar" (and vice versa)
    strip = "REPLACE(REPLACE(LOWER({c}),' ',''),'-','')"
    for col, val in (("area", area), ("bedrooms", bedrooms),
                     ("region", region), ("country", country)):
        if val and col in _KIND_CORE + _KIND_EXTRA[kind]:
            q += f" AND {strip.format(c=col)} LIKE ?"
            args.append(f"%{_norm(val)}%")
    if city:
        q += (f" AND ({strip.format(c='city')} LIKE ? OR "
              f"{strip.format(c='area')} LIKE ? OR "
              f"{strip.format(c='region')} LIKE ?)")
        args += [f"%{_norm(city)}%"] * 3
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
