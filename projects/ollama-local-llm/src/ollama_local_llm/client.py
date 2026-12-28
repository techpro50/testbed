"""Lightweight client for a local Ollama daemon."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def normalize_host(host: str | None) -> str:
    """Return a scheme-qualified Ollama base URL without a trailing slash."""
    value = (host or DEFAULT_HOST).strip() or DEFAULT_HOST
    if "://" not in value:
        value = f"http://{value}"
    return value.rstrip("/")


def load_host(host: str | None = None) -> str:
    return normalize_host(host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST)


def load_model(model: str | None = None) -> str:
    value = (model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL).strip()
    return value or DEFAULT_MODEL


class OllamaError(RuntimeError):
    """Raised when the local Ollama daemon is unreachable or returns an error."""


class Transport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Any: ...

    def stream(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Iterator[dict[str, Any]]: ...


class UrllibTransport:
    """stdlib HTTP transport so the package has no runtime third-party deps."""

    def request(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Any:
        raw = _urlopen(method, url, payload, timeout)
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned non-JSON data from {url}") from exc

    def stream(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
    ) -> Iterator[dict[str, Any]]:
        request = _build_request(method, url, payload)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(f"Ollama stream from {url} was not NDJSON") from exc
                    if isinstance(event, dict) and event.get("error"):
                        raise OllamaError(str(event["error"]))
                    if isinstance(event, dict):
                        yield event
        except urllib.error.HTTPError as exc:
            raise OllamaError(_http_error_message(exc, url)) from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {url}. Is the daemon running?"
            ) from exc


def _build_request(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
) -> urllib.request.Request:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    return urllib.request.Request(url, data=data, headers=headers, method=method)


def _urlopen(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    timeout: float,
) -> bytes:
    request = _build_request(method, url, payload)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise OllamaError(_http_error_message(exc, url)) from exc
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Could not reach Ollama at {url}. Is the daemon running?"
        ) from exc


def _http_error_message(exc: urllib.error.HTTPError, url: str) -> str:
    body = ""
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001 - best-effort error text
        body = ""
    detail = f": {body}" if body else ""
    return f"Ollama HTTP {exc.code} from {url}{detail}"


class OllamaClient:
    """Talk to Ollama's local REST API on localhost (or OLLAMA_HOST)."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 120.0,
        transport: Transport | None = None,
    ) -> None:
        self.host = load_host(host)
        self.model = load_model(model)
        self.timeout = timeout
        self.transport: Transport = transport or UrllibTransport()

    def _url(self, path: str) -> str:
        return f"{self.host}{path}"

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        stream: bool = True,
        options: Mapping[str, Any] | None = None,
    ) -> str | Iterator[str]:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [dict(message) for message in messages],
            "stream": stream,
        }
        if options:
            payload["options"] = dict(options)

        if stream:
            return self._chat_stream(payload)
        data = self.transport.request("POST", self._url("/api/chat"), payload, self.timeout)
        return _message_content(data)

    def _chat_stream(self, payload: Mapping[str, Any]) -> Iterator[str]:
        for event in self.transport.stream(
            "POST", self._url("/api/chat"), payload, self.timeout
        ):
            token = _message_content(event)
            if token:
                yield token

    def tags(self) -> list[dict[str, Any]]:
        data = self.transport.request("GET", self._url("/api/tags"), None, self.timeout)
        models = data.get("models", []) if isinstance(data, dict) else []
        return [item for item in models if isinstance(item, dict)]

    def ps(self) -> list[dict[str, Any]]:
        data = self.transport.request("GET", self._url("/api/ps"), None, self.timeout)
        models = data.get("models", []) if isinstance(data, dict) else []
        return [item for item in models if isinstance(item, dict)]

    def embeddings(
        self,
        prompt: str,
        *,
        model: str | None = None,
    ) -> list[float]:
        embed_model = model or DEFAULT_EMBED_MODEL
        payload = {"model": embed_model, "prompt": prompt}
        try:
            data = self.transport.request(
                "POST", self._url("/api/embeddings"), payload, self.timeout
            )
            vector = _extract_embedding(data)
            if vector:
                return vector
        except OllamaError:
            data = None

        # Newer Ollama builds prefer /api/embed with `input`.
        fallback = self.transport.request(
            "POST",
            self._url("/api/embed"),
            {"model": embed_model, "input": prompt},
            self.timeout,
        )
        vector = _extract_embedding(fallback)
        if not vector:
            raise OllamaError("Ollama returned an empty embedding vector")
        return vector

    def create(
        self,
        name: str,
        modelfile: str,
        *,
        stream: bool = False,
    ) -> dict[str, Any] | Iterator[dict[str, Any]]:
        payload = {
            "name": name,
            "model": name,
            "modelfile": modelfile,
            "stream": stream,
        }
        if stream:
            return self.transport.stream(
                "POST", self._url("/api/create"), payload, self.timeout
            )
        data = self.transport.request("POST", self._url("/api/create"), payload, self.timeout)
        return data if isinstance(data, dict) else {"status": "success"}


def _message_content(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    message = data.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        return content if isinstance(content, str) else ""
    response = data.get("response")
    return response if isinstance(response, str) else ""


def _extract_embedding(data: Any) -> list[float]:
    if not isinstance(data, dict):
        return []
    embedding = data.get("embedding")
    if isinstance(embedding, list) and embedding and isinstance(embedding[0], (int, float)):
        return [float(value) for value in embedding]
    embeddings = data.get("embeddings")
    if (
        isinstance(embeddings, list)
        and embeddings
        and isinstance(embeddings[0], list)
    ):
        return [float(value) for value in embeddings[0]]
    return []
