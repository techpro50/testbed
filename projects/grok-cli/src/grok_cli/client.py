"""OpenAI-compatible client factory for the xAI API."""

from __future__ import annotations

from typing import Any, Protocol

from grok_cli.config import Settings


class ChatClient(Protocol):
    chat: Any


def create_client(settings: Settings) -> ChatClient:
    from openai import OpenAI

    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)
