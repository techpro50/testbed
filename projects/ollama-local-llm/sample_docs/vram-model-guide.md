# 8 GB VRAM model guide

Recommended local models for this 8 GB laptop GPU:

- `llama3.2:3b` uses about 2.4 GB and can run with `num_ctx` 8192.
- `qwen2.5:7b-instruct-q4_K_M` uses about 4.7 GB and should stay at `num_ctx` 4096.
- `mistral:7b-instruct-q4_K_M` uses about 4.4 GB at `num_ctx` 4096.
- `deepseek-r1:7b` is a reasoning model around 4.7 GB; keep context at 4096.
- `nomic-embed-text` is the embedding model for offline RAG and uses well under 1 GB.

A 14B Q4 model is about 9 GB and will not fully offload on this GPU.
