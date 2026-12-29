"""Voice round-trip: TTS an Amharic question -> POST audio -> get
transcript + answer + audio back."""
import base64
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from helpdesk.channels.tts import synthesize

tmp = Path(tempfile.gettempdir())
question = "የልጄ ውጤት እንዴት ማየት እችላለሁ?"
print("Synthesizing question:", question)
mp3 = synthesize(question, "am")
print("question audio bytes:", len(mp3))
(tmp / "q.mp3").write_bytes(mp3)

boundary = "x" * 24
body = (f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="q.mp3"\r\n'
        f"Content-Type: audio/mpeg\r\n\r\n").encode() + mp3 + \
       f"\r\n--{boundary}--\r\n".encode()
req = urllib.request.Request(
    "http://localhost:8300/api/chat/audio?voice=true", data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
r = json.load(urllib.request.urlopen(req, timeout=300))

print("=" * 60)
print("transcript:", r["transcript"])
print("answer:", r["answer"])
print(f"[lang={r['lang']} escalated={r['escalated']} sources={r['sources']}]")
print("reply audio bytes:", len(r.get("audio_b64") or ""))
if r.get("audio_b64"):
    (tmp / "a.mp3").write_bytes(base64.b64decode(r["audio_b64"]))
    print("wrote", tmp / "a.mp3")
