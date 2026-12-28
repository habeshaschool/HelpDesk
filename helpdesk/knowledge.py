"""FAQ knowledge store — JSON-seeded, token-overlap retrieval.

Deliberately simple for the prototype: Amharic and English both
tokenize fine on whitespace+punctuation. Embedding-based retrieval
(intfloat/multilingual-e5) is the upgrade path once the corpus grows.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import config

_WS = re.compile(r"[^\w\u1200-\u137F]+")

# question scaffolding, not topical content — excluded from retrieval
# scoring so phrasing doesn't beat subject matter
_STOP = frozenset("""
    እንዴት እችላለሁ እችላለሁ እፈልጋለሁ ምንድን ነው ናት ነው ምን እንደ ነህ ነሽ አለ አለው
    ለምን ለማግኘት እወዳለሁ ይሆን እሆናለሁ እወዳለሁ እወዳለሁ
    how do i can you what is the a an to for of is it my me i
    """.split())


def _tokens(text: str) -> frozenset:
    def keep(t: str) -> bool:
        if t in _STOP:
            return False
        if len(t) > 2:
            return True
        # 2-char tokens are common words in Amharic (ቤት, ሥራ, ጤፍ) but
        # noise in Latin — keep them only when Ethiopic
        return len(t) == 2 and any("\u1200" <= c <= "\u137f" for c in t)
    return frozenset(t for t in _WS.split(text.lower()) if keep(t))


@dataclass
class Faq:
    id: str
    category: str
    q_am: str
    a_am: str
    q_en: str
    a_en: str
    _tokens: frozenset = frozenset()

    def tokens(self) -> frozenset:
        if not self._tokens:
            text = f"{self.q_am} {self.a_am} {self.q_en} {self.a_en} {self.category}"
            object.__setattr__(self, "_tokens", _tokens(text))
        return self._tokens


class FaqStore:
    def __init__(self, path=None):
        self.faqs: list[Faq] = []
        p = path or config.FAQ_JSON
        if p.exists():
            for row in json.loads(p.read_text(encoding="utf-8")):
                self.faqs.append(Faq(**row))

    def _score(self, query: str):
        q = _tokens(query)
        return sorted(
            ((len(q & f.tokens()), f) for f in self.faqs),
            key=lambda x: -x[0])

    def search(self, query: str, k: int | None = None) -> list[Faq]:
        return [f for s, f in self._score(query) if s > 0][:k or config.CTX_FAQ]

    def best_score(self, query: str) -> int:
        scored = self._score(query)
        return scored[0][0] if scored else 0

    def add(self, faq: Faq):
        self.faqs.append(faq)


BIZ_DIR = config.ROOT / "helpdesk" / "data" / "biz"
_stores: dict[str, tuple[FaqStore, float]] = {}


def get_store(biz: str | None) -> FaqStore:
    """Per-tenant FAQ store — data/biz/<slug>.json, falling back to the
    default faq.json. Reloads when the file's mtime changes, so tenants
    can update their knowledge without a restart."""
    slug = (biz or "default").strip().lower()
    p = BIZ_DIR / f"{slug}.json"
    p = p if p.exists() else config.FAQ_JSON
    mtime = p.stat().st_mtime
    if slug not in _stores or _stores[slug][1] != mtime:
        _stores[slug] = (FaqStore(p), mtime)
    return _stores[slug][0]


def pick_tenant(query: str) -> tuple[str, FaqStore]:
    """Auto-route: whichever tenant's knowledge best matches the query
    wins. Used when biz='auto' — no tenant specified."""
    best_slug, best_score = "default", get_store(None).best_score(query)
    for p in BIZ_DIR.glob("*.json"):
        s = get_store(p.stem).best_score(query)
        if s >= best_score and s > 0:   # ties favor a real tenant over
            best_slug, best_score = p.stem, s   # the generic default
    return best_slug, get_store(best_slug)
