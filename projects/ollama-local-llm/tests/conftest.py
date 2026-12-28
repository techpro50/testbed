from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any


class FakeTransport:
    """In-memory Ollama HTTP stand-in keyed by METHOD + path."""

    def __init__(self, routes: dict[tuple[str, str], Any] | None = None) -> None:
        self.routes = routes or {}
        self.calls: list[tuple[str, str, Mapping[str, Any] | None]] = []

    def request(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Any:
        self.calls.append((method, url, payload))
        key = (method, _path(url))
        if key not in self.routes:
            raise AssertionError(f"unexpected request {method} {url}")
        response = self.routes[key]
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(payload)
        return response

    def stream(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Iterator[dict[str, Any]]:
        self.calls.append((method, url, payload))
        key = (method, _path(url))
        if key not in self.routes:
            raise AssertionError(f"unexpected stream {method} {url}")
        response = self.routes[key]
        if isinstance(response, Exception):
            raise response
        events = response(payload) if callable(response) else response
        for event in events:
            yield event


class FakeClient:
    """Deterministic local client used by RAG and CLI tests."""

    def __init__(
        self,
        tokens: list[str] | None = None,
        *,
        model: str = "qwen2.5:7b-instruct-q4_K_M",
        host: str = "http://localhost:11434",
    ) -> None:
        self.tokens = tokens or ["Hello", " from", " Ollama"]
        self.model = model
        self.host = host
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[tuple[str, str | None]] = []
        self.running = [
            {
                "name": model,
                "model": model,
                "size_vram": 4_700_000_000,
            }
        ]

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        stream: bool = True,
        options: Mapping[str, Any] | None = None,
    ) -> str | Iterator[str]:
        self.chat_calls.append(
            {
                "messages": [dict(message) for message in messages],
                "model": model or self.model,
                "stream": stream,
                "options": dict(options) if options else None,
            }
        )
        if stream:
            return iter(self.tokens)
        return "".join(self.tokens)

    def embeddings(self, prompt: str, *, model: str | None = None) -> list[float]:
        self.embed_calls.append((prompt, model))
        return hashed_embedding(prompt)

    def tags(self) -> list[dict[str, Any]]:
        return [{"name": self.model}]

    def ps(self) -> list[dict[str, Any]]:
        return list(self.running)

    def create(self, name: str, modelfile: str, *, stream: bool = False) -> dict[str, Any]:
        return {"status": "success", "name": name, "modelfile": modelfile, "stream": stream}


def hashed_embedding(text: str, dims: int = 32) -> list[float]:
    vector = [0.0] * dims
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = digest[0] % dims
        sign = 1.0 if digest[1] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _path(url: str) -> str:
    without_host = url.split("://", 1)[-1]
    slash = without_host.find("/")
    return without_host[slash:] if slash >= 0 else "/"
