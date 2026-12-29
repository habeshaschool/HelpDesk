"""FAQ knowledge store — JSON-seeded, token-overlap retrieval.

Deliberately simple for the prototype: Amharic and English both
tokenize fine on whitespace+punctuation. Embedding-based retrieval
(intfloat/multilingual-e5) is the upgrade path once the corpus grows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .. import config, store as _store
from . import embed as _embed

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


# Ethiopic → rough Latin, so ኳሊቲቦርድ ≈ qualityboard can fuzzy-match.
# Codepoint arithmetic: series base = cp & ~7, vowel = cp - base.
_VOW = ("a", "u", "i", "a", "e", "", "o", "wa")
_CONS = {
    0x1200: "h",  0x1208: "l",  0x1210: "h",  0x1218: "m",
    0x1220: "s",  0x1228: "r",  0x1230: "s",  0x1238: "sh",
    0x1240: "q",  0x1248: "kw", 0x1250: "b",  0x1258: "v",
    0x1260: "t",  0x1268: "ch", 0x1270: "h",  0x1278: "hw",
    0x1280: "n",  0x1288: "ny", 0x1290: "a",  0x1298: "k",
    0x12A0: "kw", 0x12A8: "h",  0x12C8: "w",  0x12D0: "a",
    0x12D8: "z",  0x12E0: "zh", 0x12E8: "y",  0x12F0: "d",
    0x1300: "j",  0x1308: "g",  0x1310: "gw", 0x1320: "t",
    0x1328: "ch", 0x1330: "p",  0x1338: "ts", 0x1340: "ts",
    0x1348: "f",  0x1350: "p",
}


def _romanize(text: str) -> str:
    out = []
    for ch in text:
        cp = ord(ch)
        if 0x1200 <= cp <= 0x137F:
            base = cp & ~7
            out.append(_CONS.get(base, "") + _VOW[cp - base])
        else:
            out.append(ch)
    return "".join(out)


def _rtokens(text: str) -> frozenset:
    """Romanized tokens — one Latin script for both languages."""
    return frozenset(_romanize(t) for t in _tokens(text))


def _match(q: str, faq_rt: frozenset) -> bool:
    """Query token matches a FAQ token exactly, or fuzzily when it's a
    long word (names transliterate differently: kwalitibord≈qualityboard)."""
    if q in faq_rt:
        return True
    if len(q) < 4:
        return False
    return any(SequenceMatcher(None, q, t).ratio() >= 0.8 for t in faq_rt
               if len(t) >= 4)


@dataclass
class Faq:
    id: str
    category: str
    q_am: str
    a_am: str
    q_en: str
    a_en: str
    emb: bytes | None = None
    _q_rtokens: frozenset = frozenset()
    _all_rtokens: frozenset = frozenset()
    _vec: list | None = None

    def vec(self) -> list | None:
        if self._vec is None and self.emb:
            object.__setattr__(self, "_vec", _embed.unpack(self.emb))
        return self._vec

    def q_rtokens(self) -> frozenset:
        """Question-side tokens — matching these says the user asked
        this question, not just mentioned a word in the answer."""
        if not self._q_rtokens:
            text = f"{self.q_am} {self.q_en} {self.category}"
            object.__setattr__(self, "_q_rtokens", _rtokens(text))
        return self._q_rtokens

    def rtokens(self) -> frozenset:
        if not self._all_rtokens:
            text = f"{self.q_am} {self.a_am} {self.q_en} {self.a_en} {self.category}"
            object.__setattr__(self, "_all_rtokens", _rtokens(text))
        return self._all_rtokens


class FaqStore:
    def __init__(self, rows: list[dict]):
        self.faqs: list[Faq] = [Faq(**{k: r.get(k, "") for k in
            ("id", "category", "q_am", "a_am", "q_en", "a_en")},
            emb=r.get("emb")) for r in rows]

    def _score(self, query: str) -> tuple[list, bool]:
        """Returns (scored_rows, semantic?) — semantic when the embedder
        is up so callers can pick the right score threshold."""
        q = _rtokens(query)
        qv = _embed.embed(query, kind="query")
        semantic = qv is not None
        out = []
        for f in self.faqs:
            # question-side token matches weigh 2× — a hit on the
            # question itself is stronger than a shared answer word
            tok = sum(2 if _match(t, f.q_rtokens())
                      else (1 if _match(t, f.rtokens()) else 0)
                      for t in q)
            if semantic and f.vec() is not None:
                # semantic path: cosine dominates, tokens are a bonus
                out.append((_embed.cosine(qv, f.vec()) * 10 + tok * 0.3, f))
            else:
                out.append((float(tok), f))
        return sorted(out, key=lambda x: -x[0]), semantic

    def search(self, query: str, k: int | None = None) -> list[Faq]:
        scored, semantic = self._score(query)
        # semantic scores run ~0–10; 2.5 ≈ cosine 0.25 — weak but
        # plausible context. Token scores are raw counts → any hit.
        cut = 2.5 if semantic else 0.0
        return [f for s, f in scored if s >= cut][:k or config.CTX_FAQ]

    def best_score(self, query: str) -> float:
        scored, _ = self._score(query)
        return scored[0][0] if scored else 0.0

    def add(self, faq: Faq):
        self.faqs.append(faq)


_stores: dict[str, tuple[FaqStore, int]] = {}


def get_store(biz: str | None) -> FaqStore:
    """Per-tenant FAQ store from the DB — reloads when the org's
    faq_version bumps (any add/edit/delete), so org admins can update
    their agent's knowledge without a restart."""
    slug = (biz or "default").strip().lower()
    if slug not in _store.orgs():
        slug = "default"
    v = _store.faq_version(slug)
    if slug not in _stores or _stores[slug][1] != v:
        # embeds any rows written without a vector (restores, direct
        # SQL) — no-op once everything has emb
        _store.backfill_embeddings(slug)
        _stores[slug] = (FaqStore(_store.faq_rows(slug)), v)
    return _stores[slug][0]


def pick_tenant(query: str) -> tuple[str, FaqStore]:
    """Auto-route: whichever tenant's knowledge best matches the query
    wins. Used when biz='auto' — no tenant specified."""
    best_slug, best_score = "default", get_store(None).best_score(query)
    for slug in _store.orgs():
        if slug == "default":
            continue
        s = get_store(slug).best_score(query)
        if s >= best_score and s > 0:   # ties favor a real tenant over
            best_slug, best_score = slug, s   # the generic default
    return best_slug, get_store(best_slug)
