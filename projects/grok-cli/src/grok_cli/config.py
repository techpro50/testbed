"""Environment and runtime configuration for the Grok CLI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-3-mini"


def load_dotenv_files() -> None:
    """Load `.env` from the current directory, then parents, without overriding exports."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    load_dotenv(override=False)
    here = Path.cwd()
    for candidate in (here, *here.parents):
        env_path = candidate / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)
            break


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    base_url: str = DEFAULT_BASE_URL

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key) and self.api_key != "your_api_key_here"


def load_settings(model_override: str | None = None) -> Settings:
    load_dotenv_files()
    api_key = os.environ.get("XAI_API_KEY", "").strip()
    model = (model_override or os.environ.get("GROK_MODEL") or DEFAULT_MODEL).strip()
    if not model:
        model = DEFAULT_MODEL
    return Settings(api_key=api_key, model=model, base_url=DEFAULT_BASE_URL)


def require_api_key(settings: Settings) -> None:
    if not settings.has_api_key:
        raise SystemExit(
            "Missing XAI_API_KEY. Export it or add it to a .env file. "
            "See .env.example."
        )
