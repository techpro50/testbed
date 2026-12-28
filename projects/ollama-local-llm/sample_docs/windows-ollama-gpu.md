# Windows 11 Ollama GPU offload

This laptop uses an NVIDIA RTX 5060 Laptop GPU with 8 GB of VRAM and 64 GB of system RAM.

Ollama should keep quantized 3B and 7B models on the GPU when `nvidia-smi` shows the CUDA process and `ollama ps` reports a non-zero `size_vram` / PROCESSOR split of `100% GPU`.

If a model spills to CPU, lower `num_ctx`, close other GPU apps, or switch to a smaller tag such as `llama3.2:3b`.

The local REST API listens on `http://localhost:11434` unless `OLLAMA_HOST` is set.
