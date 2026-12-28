"""Offline RAG over local Markdown and text files using Ollama embeddings."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ollama_local_llm.client import DEFAULT_EMBED_MODEL, DEFAULT_MODEL

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4
TEXT_SUFFIXES = {".md", ".txt"}


class SupportsEmbedAndChat(Protocol):
    model: str

    def embeddings(self, prompt: str, *, model: str | None = None) -> list[float]: ...

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        stream: bool = True,
        options: dict[str, Any] | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class RagAnswer:
    question: str
    answer: str
    hits: tuple[Hit, ...]

    def formatted(self) -> str:
        lines = [self.answer.rstrip(), "", "Citations:"]
        if not self.hits:
            lines.append("- (no local chunks retrieved)")
            return "\n".join(lines)
        for index, hit in enumerate(self.hits, start=1):
            snippet = " ".join(hit.chunk.text.split())
            if len(snippet) > 160:
                snippet = snippet[:157] + "..."
            lines.append(
                f"- [{index}] {hit.chunk.source} (score {hit.score:.3f}): {snippet}"
            )
        return "\n".join(lines)


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks, preferring paragraph breaks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    paragraphs = [part.strip() for part in normalized.split("\n\n") if part.strip()]
    packed: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            packed.append(current)
        if len(paragraph) <= chunk_size:
            current = paragraph
            continue
        packed.extend(_window_chunks(paragraph, chunk_size, overlap))
        current = ""
    if current:
        packed.append(current)

    if overlap == 0 or len(packed) <= 1:
        return packed

    overlapped: list[str] = [packed[0]]
    for previous, chunk in zip(packed, packed[1:]):
        prefix = previous[-overlap:]
        overlapped.append(f"{prefix}{chunk}" if not chunk.startswith(prefix) else chunk)
    return overlapped


def _window_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end].strip())
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def iter_documents(root: Path) -> Iterable[tuple[Path, str]]:
    if root.is_file():
        if root.suffix.lower() in TEXT_SUFFIXES:
            yield root, root.read_text(encoding="utf-8")
        return
    if not root.is_dir():
        raise FileNotFoundError(f"Document path not found: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            yield path, path.read_text(encoding="utf-8")


def build_index(
    docs_path: Path,
    client: SupportsEmbedAndChat,
    *,
    embed_model: str = DEFAULT_EMBED_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    source_root: Path | None = None,
) -> dict[str, Any]:
    root = source_root or (docs_path if docs_path.is_dir() else docs_path.parent)
    records: list[dict[str, Any]] = []
    for path, text in iter_documents(docs_path):
        relative = _relative_source(path, root)
        for offset, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            vector = client.embeddings(chunk, model=embed_model)
            records.append(
                {
                    "id": f"{relative}#{offset}",
                    "source": relative,
                    "text": chunk,
                    "embedding": vector,
                }
            )
    return {
        "embed_model": embed_model,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunks": records,
    }


def save_index(index: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")


def load_index(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"RAG index not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "chunks" not in data:
        raise ValueError(f"Invalid RAG index: {path}")
    return data


def index_chunks(index: dict[str, Any]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for item in index.get("chunks", []):
        if not isinstance(item, dict):
            continue
        embedding = item.get("embedding") or []
        chunks.append(
            Chunk(
                chunk_id=str(item.get("id", "")),
                source=str(item.get("source", "")),
                text=str(item.get("text", "")),
                embedding=tuple(float(value) for value in embedding),
            )
        )
    return chunks


def retrieve(
    index: dict[str, Any],
    query_embedding: Sequence[float],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[Hit]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    scored = [
        Hit(chunk=chunk, score=cosine_similarity(query_embedding, chunk.embedding))
        for chunk in index_chunks(index)
    ]
    scored.sort(key=lambda hit: hit.score, reverse=True)
    return scored[:top_k]


def build_rag_messages(question: str, hits: Sequence[Hit]) -> list[dict[str, str]]:
    context_blocks = []
    for index, hit in enumerate(hits, start=1):
        context_blocks.append(f"[{index}] {hit.chunk.source}\n{hit.chunk.text}")
    context = "\n\n".join(context_blocks) if context_blocks else "(no matching local notes)"
    system = (
        "You are a local assistant answering only from the provided notes. "
        "Cite sources with bracket numbers like [1]. If the notes do not contain "
        "the answer, say you do not know from the local index."
    )
    user = f"Notes:\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ask(
    client: SupportsEmbedAndChat,
    index: dict[str, Any],
    question: str,
    *,
    chat_model: str | None = None,
    embed_model: str | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> RagAnswer:
    model_for_embed = embed_model or str(index.get("embed_model") or DEFAULT_EMBED_MODEL)
    query_embedding = client.embeddings(question, model=model_for_embed)
    hits = retrieve(index, query_embedding, top_k=top_k)
    messages = build_rag_messages(question, hits)
    reply = client.chat(
        messages,
        model=chat_model or getattr(client, "model", DEFAULT_MODEL),
        stream=False,
    )
    answer = reply if isinstance(reply, str) else "".join(reply)
    return RagAnswer(question=question, answer=answer, hits=tuple(hits))


def _relative_source(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name
