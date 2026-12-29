"""Multilingual embeddings — intfloat/multilingual-e5-small on
onnxruntime (quantized Xenova export, no torch).

Maps semantically equal text in Amharic and English to nearly the same
vector — this is what makes cross-script FAQ retrieval work. Lazy-loaded
(~120MB first download, cached in HF cache after).
"""
from __future__ import annotations

import logging
import struct

from .. import config

log = logging.getLogger(__name__)

_REPO = "Xenova/multilingual-e5-small"     # onnx export
_TOK = "intfloat/multilingual-e5-small"
_session = _tok = None


def _load():
    global _session, _tok
    if _session is None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        onnx = hf_hub_download(_REPO, "onnx/model_quantized.onnx")
        _session = ort.InferenceSession(
            onnx, providers=["CPUExecutionProvider"])
        _tok = AutoTokenizer.from_pretrained(_TOK)
    return _session, _tok


def embed(text: str, kind: str = "passage") -> list[float] | None:
    """384-dim unit vector, or None if the model can't load.
    e5 wants 'query: '/'passage: ' prefixes for asymmetric retrieval."""
    try:
        sess, tok = _load()
        enc = tok(f"{kind}: {text}", return_tensors="np",
                  truncation=True, max_length=512)
        feed = dict(enc)
        if "token_type_ids" not in feed:
            import numpy as np
            feed["token_type_ids"] = np.zeros_like(enc["input_ids"])
        outs = sess.run(None, feed)[0][0]
        mask = enc["attention_mask"][0]
        vec = (outs * mask[:, None]).sum(axis=0) / max(mask.sum(), 1)
        n = float((vec * vec).sum() ** 0.5)
        return (vec / (n or 1.0)).tolist()
    except Exception:
        log.exception("embed failed — falling back to token matching")
        return None


def pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob)//4}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
