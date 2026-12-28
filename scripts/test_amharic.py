"""Quick smoke test for the local Amharic model via Ollama /api/chat."""
import json
import urllib.request

PROMPTS = [
    "ሰላም! እንዴት ነህ? ስለ ኢትዮጵያ አጭር መረጃ ስጠኝ።",
    "የካፌ ቡና እንዴት እንደሚዘራ ንገረኝ።",
    "How do I reset my password?",  # english sanity check
]

for p in PROMPTS:
    payload = {
        "model": "amharic",
        "stream": False,
        "options": {"num_predict": 250},
        "messages": [{"role": "user", "content": p}],
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req))
    print("=" * 60)
    print("Q:", p)
    print("A:", r["message"]["content"])
    print("tok/s:", round(r["eval_count"] / (r["eval_duration"] / 1e9), 1))
