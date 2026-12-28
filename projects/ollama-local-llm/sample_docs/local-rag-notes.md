# Offline local RAG

The RAG pipeline in this project never leaves the laptop.

1. Read `.md` and `.txt` notes from `sample_docs/` or another local folder.
2. Chunk the text with overlap.
3. Embed each chunk with Ollama `nomic-embed-text`.
4. Store vectors in a JSON index on disk.
5. Retrieve the top chunks with cosine similarity.
6. Ask a local chat model to answer with citations such as `[1]`.

Build the index with `python -m ollama_local_llm index` and query it with `python -m ollama_local_llm ask "How much VRAM does qwen2.5 7B need?"`.
