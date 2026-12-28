from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class FakeCompletions:
    def __init__(self, owner: "FakeClient") -> None:
        self.owner = owner

    def create(self, **kwargs: Any) -> Any:
        self.owner.calls.append(kwargs)
        tokens = list(self.owner.tokens)
        if kwargs.get("stream"):
            return [_chunk(token) for token in tokens]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="".join(tokens)))]
        )


class FakeClient:
    """Minimal stand-in for openai.OpenAI used by offline tests."""

    def __init__(self, tokens: list[str] | None = None) -> None:
        self.tokens = tokens or ["Hello", " from", " Grok"]
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=FakeCompletions(self))


def _chunk(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])
