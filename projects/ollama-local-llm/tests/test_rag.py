from __future__ import annotations

from pathlib import Path

from ollama_local_llm.rag import (
    ask,
    build_index,
    chunk_text,
    cosine_similarity,
    load_index,
    retrieve,
    save_index,
)
from tests.conftest import FakeClient, hashed_embedding

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


def test_chunk_text_splits_long_notes_with_overlap() -> None:
    text = ("alpha " * 80) + "\n\n" + ("bravo " * 80)
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)
    assert chunks[1].startswith(chunks[0][-20:])


def test_chunk_text_rejects_bad_overlap() -> None:
    try:
        chunk_text("hello", chunk_size=10, overlap=10)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cosine_similarity_identical_and_orthogonal() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_sample_docs_are_present() -> None:
    names = {path.name for path in SAMPLE_DOCS.glob("*.md")}
    assert "windows-ollama-gpu.md" in names
    assert "vram-model-guide.md" in names
    assert "local-rag-notes.md" in names


def test_build_index_retrieve_and_ask(tmp_path: Path) -> None:
    client = FakeClient(tokens=["Use Qwen 7B Q4 at 4k context [1]."])
    index = build_index(SAMPLE_DOCS, client, chunk_size=400, overlap=40)
    assert index["embed_model"] == "nomic-embed-text"
    assert len(index["chunks"]) >= 3
    assert all(item["embedding"] for item in index["chunks"])

    index_path = tmp_path / "index.json"
    save_index(index, index_path)
    loaded = load_index(index_path)

    query = "A 14B Q4 model is about 9 GB and will not fully offload"
    hits = retrieve(loaded, hashed_embedding(query), top_k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score
    assert hits[0].chunk.source == "vram-model-guide.md"

    result = ask(client, loaded, query, top_k=2)
    formatted = result.formatted()
    assert "Qwen 7B" in formatted
    assert "vram-model-guide.md" in formatted
    assert "Citations:" in formatted
    assert "[1]" in formatted
    assert client.chat_calls[-1]["stream"] is False
    user_message = client.chat_calls[-1]["messages"][-1]["content"]
    assert "Notes:" in user_message
    assert query in user_message
