import os, sys, tempfile
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import nvidia.cublas, nvidia.cudnn
for p in list(nvidia.cublas.__path__) + list(nvidia.cudnn.__path__):
    d = os.path.join(p, "bin")
    if os.path.isdir(d):
        os.add_dll_directory(d)

from faster_whisper import WhisperModel

q = Path(tempfile.gettempdir()) / "q.mp3"
for device, ct in [("cpu", "int8"), ("cuda", "float16")]:
    try:
        m = WhisperModel("small", device=device, compute_type=ct)
        segs, info = m.transcribe(str(q))
        text = " ".join(s.text for s in segs)
        print(f"[{device}] lang={info.language} p={info.language_probability:.2f}")
        print(f"[{device}] text={text!r}\n")
    except Exception as e:
        print(f"[{device}] FAILED: {e}\n")
