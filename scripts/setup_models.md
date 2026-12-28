# Model setup

## Amharic model (`amharic` in Ollama)

Download the GGUF and register:

```powershell
mkdir amharic-models; cd amharic-models
curl -L -o kuzi-amharic-4b-q4km.gguf `
  "https://huggingface.co/abdukuzi45/Kuzi-Qwen3.5-4B-Amharic-SFT-16K-Step6000-GGUF/resolve/main/Kuzi-Qwen3.5-4B-Amharic-SFT-16K-Step6000-Q4_K_M.gguf"
```

`Modelfile`:

```
FROM ./kuzi-amharic-4b-q4km.gguf
PARAMETER temperature 0.3
PARAMETER repeat_penalty 1.15
PARAMETER num_ctx 8192
```

```powershell
ollama create amharic -f Modelfile
```

## Fallbacks if the Qwen3.5 arch isn't supported

- `mradermacher/Llama-3.2-1B-Amharic-Instruct-GGUF` (llama arch, tiny)
- `b1n1yam/qwen-amh-2b` (Addis AI; convert to GGUF with llama.cpp)
- `zee713/zer-qwen-lite-gguf` (Qwen2.5-1.5B Amharic chat)

## English model

```powershell
ollama pull llama3.1:8b
```

## Production target

`b1n1yam/gemma-2-27b-amharic-alpaca-sft` (~19 GB at Q4) — needs the
planned GPU server; doesn't fit a laptop GPU.
