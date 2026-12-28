from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


class FakeClient:
    def __init__(self, content: str = "Root cause: uplink flap.\nChecklist:\n1. Replace optic.") -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )
