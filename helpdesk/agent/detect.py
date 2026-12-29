"""Language routing: Ge'ez (Ethiopic) script detection.

Amharic/Tigrinya text lives in U+1200–U+137F (+ supplements). Any
meaningful presence of the block routes to the Amharic model; pure
Latin goes to the English model. Mixed text with some Ethiopic is
treated as Amharic — users code-switch and the Amharic model handles
English fine.
"""
from __future__ import annotations

GEEZ = (0x1200, 0x137F)
GEEZ_EXT = (0x2D80, 0x2DDF)
GEEZ_SUP = (0x1380, 0x139F)


def _is_geez(ch: str) -> bool:
    o = ord(ch)
    return (GEEZ[0] <= o <= GEEZ[1]) or (GEEZ_EXT[0] <= o <= GEEZ_EXT[1]) \
        or (GEEZ_SUP[0] <= o <= GEEZ_SUP[1])


def detect_lang(text: str) -> str:
    """'am' if any Ethiopic chars present, else 'en'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    return "am" if any(_is_geez(c) for c in letters) else "en"
