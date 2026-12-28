"""Conversation state and streaming completions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

DEFAULT_SYSTEM_PROMPT = "You are Grok, a helpful assistant. Answer clearly and concisely."


class ChatSession:
    """In-memory chat session with a system prompt and rolling history."""

    def __init__(
        self,
        client: Any,
        model: str,
        system_prompt: str | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.history: list[dict[str, str]] = []

    def messages(self) -> list[dict[str, str]]:
        payload = [{"role": "system", "content": self.system_prompt}]
        payload.extend(self.history)
        return payload

    def clear(self) -> None:
        self.history.clear()

    def set_model(self, model: str) -> None:
        cleaned = model.strip()
        if not cleaned:
            raise ValueError("Model name cannot be empty.")
        self.model = cleaned

    def add_user(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.history.append({"role": "assistant", "content": content})

    def complete(self, user_text: str, stream: bool = True) -> str | Iterator[str]:
        self.add_user(user_text)
        if stream:
            return self._stream()
        return self._complete_once()

    def _complete_once(self) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages(),
            stream=False,
        )
        content = response.choices[0].message.content or ""
        self.add_assistant(content)
        return content

    def _stream(self) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages(),
            stream=True,
        )
        chunks: list[str] = []
        for event in stream:
            delta = _delta_content(event)
            if delta:
                chunks.append(delta)
                yield delta
        self.add_assistant("".join(chunks))


def _delta_content(event: Any) -> str:
    choices = getattr(event, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    content = getattr(delta, "content", None)
    return content or ""
