"""Allow-listed tool registry with OpenAI-style JSON-schema definitions."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from grok_tool_agent.tools.snippet import ANALYZE_SNIPPET_SCHEMA, analyze_snippet
from grok_tool_agent.tools.subnet import CALCULATE_SUBNET_SCHEMA, calculate_subnet
from grok_tool_agent.tools.transfer import ESTIMATE_TRANSFER_SCHEMA, estimate_transfer

ToolFn = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolFn

    def openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].openai_spec() for name in self.names()]

    def execute(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        if name not in self._tools:
            return {"ok": False, "error": f"unknown tool: {name}"}

        try:
            payload = _coerce_arguments(arguments)
            result = self._tools[name].handler(**payload)
        except TypeError as exc:
            return {"ok": False, "error": f"invalid arguments for {name}: {exc}"}
        except Exception as exc:  # noqa: BLE001 - tool errors are returned to the model
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "result": result}


def _coerce_arguments(arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        parsed = json.loads(arguments)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        return parsed
    if isinstance(arguments, dict):
        return arguments
    raise ValueError("tool arguments must be a JSON object")


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="calculate_subnet",
            description=(
                "Calculate IPv4 or IPv6 subnet details from CIDR notation, including "
                "network address, mask, usable hosts, and host range."
            ),
            parameters=CALCULATE_SUBNET_SCHEMA,
            handler=calculate_subnet,
        )
    )
    registry.register(
        Tool(
            name="estimate_transfer",
            description=(
                "Estimate data transfer time from payload size and bandwidth, with "
                "optional overhead, efficiency, and parallel HPC streams."
            ),
            parameters=ESTIMATE_TRANSFER_SCHEMA,
            handler=estimate_transfer,
        )
    )
    registry.register(
        Tool(
            name="analyze_snippet",
            description=(
                "Analyze a local JSON or text snippet: structure, keys, depth, "
                "line counts, and frequent tokens. Does not read files."
            ),
            parameters=ANALYZE_SNIPPET_SCHEMA,
            handler=analyze_snippet,
        )
    )
    return registry
