# ollama-local-llm

Build and run a local LLM on a Windows 11 laptop with an NVIDIA RTX 5060 Laptop GPU (8 GB VRAM, 64 GB system RAM) using [Ollama](https://ollama.com). Chat, custom Modelfiles, VRAM-aware model picks, and an offline RAG CLI all stay on the machine.

The Python package talks to Ollama's local REST API at `http://localhost:11434` (`OLLAMA_HOST` / `OLLAMA_MODEL`). Tests mock HTTP and do not need a live daemon.

## Recommended models for 8 GB VRAM

Leave about 0.75 GB free for the Windows desktop and CUDA context. Footprints below are approximate Q4_K_M (or F16 for embeddings) sizes.

| Model | Role | Approx. VRAM | Ideal `num_ctx` | Notes |
| --- | --- | --- | --- | --- |
| `llama3.2:3b` | chat | 2.4 GB | 8192 | Fast daily driver with room for a long context |
| `qwen2.5:7b-instruct-q4_K_M` | chat | 4.7 GB | 4096 | Best general 7B fit on this GPU |
| `mistral:7b-instruct-q4_K_M` | chat | 4.4 GB | 4096 | Slightly smaller 7B instruct option |
| `deepseek-r1:7b` | reason | 4.7 GB | 4096 | Keep context at 4k so reasoning stays on GPU |
| `nomic-embed-text` | embed | 0.4 GB | 2048 | Embeddings for the offline RAG index |

A 14B Q4 model is about 9 GB and will spill off this GPU. Use `python -m ollama_local_llm recommend --vram-gb 8` to reprint the catalog.

## Windows 11 + Ollama quickstart

### 1. Install the NVIDIA driver and Ollama

1. Install the current NVIDIA driver so `nvidia-smi` works in PowerShell.
2. Install Ollama from [ollama.com/download/windows](https://ollama.com/download/windows).
3. Reopen PowerShell and confirm both tools:

```powershell
nvidia-smi
ollama --version
```

Ollama starts a background service. The API should answer on `http://localhost:11434`.

### 2. Pull 8 GB-friendly models

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull llama3.2:3b
ollama pull mistral:7b-instruct-q4_K_M
ollama pull deepseek-r1:7b
ollama pull nomic-embed-text
```

Or preview the helper script first:

```powershell
cd projects\ollama-local-llm
powershell -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1
```

The script checks `nvidia-smi` and `ollama`, pulls `qwen2.5:7b-instruct-q4_K_M` (override with `-Model`) plus `nomic-embed-text`, and runs `ollama create`.

### 3. Confirm GPU offload

Start a short generation, then inspect the GPU:

```powershell
ollama run qwen2.5:7b-instruct-q4_K_M "Say hello from the laptop GPU."
nvidia-smi
ollama ps
```

You want an `ollama` process in `nvidia-smi` and `ollama ps` showing the model on GPU (`100% GPU` / non-zero VRAM). If it spills to CPU, drop to `llama3.2:3b` or lower `num_ctx`.

### 4. Create a custom model from a Modelfile

```powershell
ollama create architect -f .\modelfiles\Modelfile.architect
ollama create coder -f .\modelfiles\Modelfile.coder
ollama run architect "Sketch a 2-node GPU box for local RAG."
```

Both Modelfiles set `PARAMETER num_ctx 4096`. The architect model uses `temperature 0.3`.

### 5. Run the local chat and offline RAG CLI

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m ollama_local_llm chat
python -m ollama_local_llm recommend --vram-gb 8
python -m ollama_local_llm index
python -m ollama_local_llm ask "How much VRAM does qwen2.5 7B need?"
```

Interactive chat commands: `/model`, `/model llama3.2:3b`, `/ps`, `/clear`, `/help`, `/quit`.

RAG reads `sample_docs/*.md`, embeds chunks with `nomic-embed-text`, writes `.ollama-rag-index.json`, retrieves top-k chunks by cosine similarity, and answers with citations. Nothing is sent off the laptop.

## Linux / macOS notes

The same Python CLI works anywhere Ollama is listening:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m ollama_local_llm recommend
pytest
```

`recommend` auto-detects VRAM with `nvidia-smi` when that tool is on `PATH`.

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama daemon URL or `host:port` |
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct-q4_K_M` | Chat / RAG answer model |

## Tests

```bash
pytest
```

The suite mocks Ollama HTTP responses and covers the client, VRAM recommender, chunking / cosine similarity RAG path, and CLI subcommands.
