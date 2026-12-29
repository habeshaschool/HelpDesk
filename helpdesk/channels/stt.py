"""Speech-to-text.

Amharic: hohe-asr-amharic (Wav2Vec2-BERT CTC, int8 ONNX, CPU) — stock
whisper can't write Ethiopic script, it transliterates into Arabic.
English/other: faster-whisper `small` as fallback, used when the hohe
transcript contains no Ethiopic characters.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile

from .. import config

log = logging.getLogger(__name__)

HOHE_REPO = "clixahealth/hohe-asr-amharic-onnx"
HOHE_FEAT_REPO = "snapwre/hohe-asr-amharic"

_hohe = None       # (session, labels, blank_id, extractor)
_whisper = None
_GEEZ_RE = re.compile(r"[\u1200-\u137F]")
_TAG_RE = re.compile(r"^\[(AMH|ORM|TIR|WAL|SID|ENG)\]\s*")


def _cuda_dll_dirs():
    """pip nvidia-* wheels ship cuBLAS/cuDNN DLLs — register them so
    ctranslate2 can find them (Windows has no ldconfig)."""
    try:
        import nvidia.cublas, nvidia.cudnn
        dirs = [os.path.join(p, "bin") for p in
                list(nvidia.cublas.__path__) + list(nvidia.cudnn.__path__)]
        return [d for d in dirs if os.path.isdir(d)]
    except ImportError:
        return []


def _get_hohe():
    global _hohe
    if _hohe is None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import SeamlessM4TFeatureExtractor
        onnx = hf_hub_download(HOHE_REPO, "model.int8.onnx")
        toks = json.loads(open(
            hf_hub_download(HOHE_REPO, "tokens.json"),
            encoding="utf-8").read())
        extractor = SeamlessM4TFeatureExtractor.from_pretrained(HOHE_FEAT_REPO)
        _hohe = (ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]),
                 toks["labels"], toks["blank"], extractor)
        log.info("hohe amharic asr loaded")
    return _hohe


def _ctc_decode(logits, labels, blank) -> str:
    ids = logits.argmax(-1)[0].tolist()
    out, prev = [], None
    for i in ids:
        if i != blank and i != prev:
            out.append(labels[i])
        prev = i
    return "".join(out).replace("|", " ").strip()


def _hohe_text(pcm) -> str:
    sess, labels, blank, feat = _get_hohe()
    inputs = feat(pcm, sampling_rate=16000, return_tensors="np")
    logits = sess.run(None, {"input_features": inputs["input_features"]})[0]
    return _TAG_RE.sub("", _ctc_decode(logits, labels, blank))


def _get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        for d in _cuda_dll_dirs():
            os.add_dll_directory(d)
        try:
            _whisper = WhisperModel(config.WHISPER, device="cuda",
                                    compute_type="float16")
            log.info("whisper %s on cuda", config.WHISPER)
        except Exception:
            log.warning("whisper cuda unavailable — using cpu int8")
            _whisper = WhisperModel(config.WHISPER, device="cpu",
                                    compute_type="int8")
    return _whisper


def transcribe(audio: bytes, suffix: str = ".ogg") -> dict:
    """Audio bytes → {text, lang}."""
    from faster_whisper.audio import decode_audio

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio)
        path = f.name
    pcm = decode_audio(path, sampling_rate=16000)

    # Routing: whisper's *detection* is reliable for English even though
    # its Amharic orthography is broken — 'en' → whisper, anything
    # else → hohe (Amharic/Oromo/Tigrinya/... get misdetected by
    # whisper as te/ar/mt, which still correctly routes to hohe).
    m = _get_whisper()
    if m.detect_language(pcm)[0] == "en":
        segs, info = m.transcribe(pcm, language="en")
        return {"text": " ".join(s.text for s in segs).strip(),
                "lang": "en"}

    text = _hohe_text(pcm)
    return {"text": text,
            "lang": "am" if _GEEZ_RE.search(text) else "en"}
