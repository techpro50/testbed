from __future__ import annotations

from ollama_local_llm.client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
    OllamaError,
    load_host,
    load_model,
    normalize_host,
)
from tests.conftest import FakeTransport


def test_normalize_host_adds_scheme_and_strips_slash() -> None:
    assert normalize_host("localhost:11434") == "http://localhost:11434"
    assert normalize_host("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert normalize_host("") == DEFAULT_HOST


def test_client_reads_env(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    client = OllamaClient(transport=FakeTransport())
    assert client.host == "http://127.0.0.1:11434"
    assert client.model == "llama3.2:3b"
    assert load_host() == "http://127.0.0.1:11434"
    assert load_model() == "llama3.2:3b"


def test_chat_stream_yields_tokens() -> None:
    transport = FakeTransport(
        {
            ("POST", "/api/chat"): [
                {"message": {"role": "assistant", "content": "GPU"}, "done": False},
                {"message": {"role": "assistant", "content": " ready"}, "done": True},
            ]
        }
    )
    client = OllamaClient(host=DEFAULT_HOST, model=DEFAULT_MODEL, transport=transport)
    tokens = list(client.chat([{"role": "user", "content": "status?"}], stream=True))
    assert tokens == ["GPU", " ready"]
    method, url, payload = transport.calls[0]
    assert method == "POST"
    assert url.endswith("/api/chat")
    assert payload is not None
    assert payload["stream"] is True
    assert payload["model"] == DEFAULT_MODEL


def test_chat_no_stream_returns_full_text() -> None:
    transport = FakeTransport(
        {
            ("POST", "/api/chat"): {
                "message": {"role": "assistant", "content": "full reply"},
                "done": True,
            }
        }
    )
    client = OllamaClient(transport=transport)
    reply = client.chat([{"role": "user", "content": "hi"}], stream=False)
    assert reply == "full reply"
    assert transport.calls[0][2]["stream"] is False


def test_tags_ps_embeddings_and_create() -> None:
    transport = FakeTransport(
        {
            ("GET", "/api/tags"): {"models": [{"name": "llama3.2:3b"}]},
            ("GET", "/api/ps"): {"models": [{"name": "llama3.2:3b", "size_vram": 2_400_000_000}]},
            ("POST", "/api/embeddings"): {"embedding": [0.1, 0.2, 0.3]},
            ("POST", "/api/create"): {"status": "success"},
        }
    )
    client = OllamaClient(transport=transport)

    assert client.tags()[0]["name"] == "llama3.2:3b"
    assert client.ps()[0]["size_vram"] == 2_400_000_000
    assert client.embeddings("vram notes") == [0.1, 0.2, 0.3]
    created = client.create("architect", "FROM qwen2.5:7b-instruct-q4_K_M")
    assert created["status"] == "success"
    create_payload = transport.calls[-1][2]
    assert create_payload is not None
    assert create_payload["name"] == "architect"
    assert "FROM qwen2.5" in create_payload["modelfile"]


def test_embeddings_falls_back_to_embed_endpoint() -> None:
    transport = FakeTransport(
        {
            ("POST", "/api/embeddings"): OllamaError("not found"),
            ("POST", "/api/embed"): {"embeddings": [[0.5, 0.25]]},
        }
    )
    client = OllamaClient(transport=transport)
    assert client.embeddings("chunk") == [0.5, 0.25]


def test_create_stream_yields_status_events() -> None:
    transport = FakeTransport(
        {
            ("POST", "/api/create"): [
                {"status": "reading model metadata"},
                {"status": "success"},
            ]
        }
    )
    client = OllamaClient(transport=transport)
    events = list(client.create("coder", "FROM llama3.2:3b", stream=True))
    assert events[-1]["status"] == "success"
