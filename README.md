# HelpDesk

Local-first bilingual (**Amharic / English**) helpdesk agent — built for
Ethiopia. Runs entirely on local LLMs via Ollama: no data leaves the
machine.

## How it works

```
question → detect script (Ge'ez → Amharic model, Latin → English model)
        → FAQ retrieval (token overlap over bilingual seed facts)
        → grounded LLM answer — no matching fact = escalate to a human,
          never invent policy
```

The Amharic model is `amharic` in Ollama — built from
`abdukuzi45/Kuzi-Qwen3.5-4B-Amharic-SFT` (GGUF Q4_K_M, ~2.8 GB).

## Run

```powershell
pip install -e .[dev]
copy .env.example .env      # edit if needed
ollama serve                # in another terminal, if not already running
helpdesk serve              # http://localhost:8300
```

```powershell
helpdesk ask "የይለፍ ቃሌን እንዴት እቀይራለሁ?"
curl -X POST http://localhost:8300/api/chat -H "Content-Type: application/json" -d "{\"message\": \"How do I pay fees?\"}"
```

## Verify

```powershell
python -X utf8 scripts/test_amharic.py   # raw model smoke test (needs Ollama)
python -m pytest                          # no LLM needed
```

## Model setup

See `scripts/setup_models.md` — one `ollama create` from a HF GGUF.

## Roadmap

- Telegram bot adapter (the real Ethiopian channel)
- Whisper Amharic voice notes
- Embedding retrieval (multilingual-e5) once the FAQ corpus grows
- Bigger Amharic model (gemma-2-27b-amharic) on the production GPU server
