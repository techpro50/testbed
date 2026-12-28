"""Safe multi-step tool-calling loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from grok_tool_agent.tools.registry import ToolRegistry

DEFAULT_SYSTEM_PROMPT = """You are a careful infrastructure assistant.
Use the provided tools for subnet math, transfer estimates, and snippet analysis.
Call a tool when the user question needs exact numbers or structured inspection.
After tools return, give a concise final answer. Do not invent tool results."""


class AgentLimitError(RuntimeError):
    """Raised when the agent exceeds the configured iteration guard."""


@dataclass
class ToolTrace:
    iteration: int
    name: str
    arguments: dict[str, Any] | str | None
    result: dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    iterations: int
    model: str
    tool_trace: list[ToolTrace] = field(default_factory=list)
    stopped_reason: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "iterations": self.iterations,
            "model": self.model,
            "stopped_reason": self.stopped_reason,
            "tool_trace": [
                {
                    "iteration": item.iteration,
                    "name": item.name,
                    "arguments": item.arguments,
                    "result": item.result,
                }
                for item in self.tool_trace
            ],
        }


class ToolAgent:
    def __init__(
        self,
        client: Any,
        registry: ToolRegistry,
        model: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 8,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.client = client
        self.registry = registry
        self.model = model
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations

    def run(self, user_prompt: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        trace: list[ToolTrace] = []

        for iteration in range(1, self.max_iterations + 1):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.registry.openai_tools(),
                tool_choice="auto",
            )
            message = response.choices[0].message
            tool_calls = list(getattr(message, "tool_calls", None) or [])

            if not tool_calls:
                answer = getattr(message, "content", None) or ""
                return AgentResult(
                    answer=answer,
                    iterations=iteration,
                    model=self.model,
                    tool_trace=trace,
                )

            messages.append(_serialize_assistant(message))
            for call in tool_calls:
                name = call.function.name
                raw_args = call.function.arguments
                parsed_args = _parse_arguments(raw_args)
                result = self.registry.execute(name, parsed_args)
                trace.append(
                    ToolTrace(
                        iteration=iteration,
                        name=name,
                        arguments=parsed_args,
                        result=result,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result),
                    }
                )

        raise AgentLimitError(
            f"Agent stopped after {self.max_iterations} iterations without a final answer."
        )


def _parse_arguments(raw: Any) -> dict[str, Any] | str | None:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return raw
        return parsed if isinstance(parsed, dict) else raw
    return str(raw)


def _serialize_assistant(message: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": getattr(message, "content", None),
    }
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments
                    if isinstance(call.function.arguments, str)
                    else json.dumps(call.function.arguments),
                },
            }
            for call in tool_calls
        ]
    return payload
