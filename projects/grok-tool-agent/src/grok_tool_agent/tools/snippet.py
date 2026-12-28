"""Local JSON / text snippet analyzer. Does not read the filesystem."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

MAX_SNIPPET_CHARS = 20_000
_WORD_RE = re.compile(r"[A-Za-z0-9_.:/-]+")


def analyze_snippet(text: str, kind: str = "auto") -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > MAX_SNIPPET_CHARS:
        raise ValueError(f"snippet exceeds {MAX_SNIPPET_CHARS} characters")

    requested = (kind or "auto").strip().lower()
    if requested not in {"auto", "json", "text"}:
        raise ValueError("kind must be auto, json, or text")

    parsed = _try_json(text)
    if requested == "json" and parsed is None:
        raise ValueError("kind is json but the snippet is not valid JSON")

    if parsed is not None and requested in {"auto", "json"}:
        return {
            "kind": "json",
            "chars": len(text),
            "json": _summarize_json(parsed),
        }

    return {
        "kind": "text",
        "chars": len(text),
        "text": _summarize_text(text),
    }


def _try_json(text: str) -> Any | None:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


def _summarize_json(value: Any, depth: int = 0) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "type": type(value).__name__,
        "depth": _json_depth(value),
    }
    if isinstance(value, dict):
        summary["key_count"] = len(value)
        summary["keys"] = list(value.keys())[:50]
        summary["value_types"] = {key: type(val).__name__ for key, val in list(value.items())[:50]}
    elif isinstance(value, list):
        summary["length"] = len(value)
        summary["item_types"] = sorted({type(item).__name__ for item in value[:100]})
    else:
        summary["preview"] = value if not isinstance(value, str) else value[:200]
    return summary


def _json_depth(value: Any) -> int:
    if isinstance(value, dict) and value:
        return 1 + max(_json_depth(item) for item in value.values())
    if isinstance(value, list) and value:
        return 1 + max(_json_depth(item) for item in value)
    if isinstance(value, (dict, list)):
        return 1
    return 0


def _summarize_text(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    words = _WORD_RE.findall(text)
    counts = Counter(word.lower() for word in words)
    return {
        "lines": len(lines),
        "blank_lines": sum(1 for line in lines if not line.strip()),
        "words": len(words),
        "unique_tokens": len(counts),
        "top_tokens": counts.most_common(8),
        "preview": text[:240],
    }


ANALYZE_SNIPPET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {
            "type": "string",
            "description": "JSON or text snippet to inspect locally",
        },
        "kind": {
            "type": "string",
            "enum": ["auto", "json", "text"],
            "description": "Force JSON or text analysis, or auto-detect",
        },
    },
    "required": ["text"],
    "additionalProperties": False,
}
