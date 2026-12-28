"""CLI for the Grok tool-calling agent."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, TextIO

from grok_tool_agent.agent import AgentLimitError, ToolAgent
from grok_tool_agent.config import load_settings, require_api_key
from grok_tool_agent.tools.registry import build_default_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-tool-agent",
        description="Multi-step Grok agent with local network and data tools.",
    )
    parser.add_argument("prompt", nargs="*", help="Question for the agent")
    parser.add_argument("--model", help="Override GROK_MODEL")
    parser.add_argument("--system", dest="system_prompt", help="Override the system prompt")
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="Print structured JSON output")
    parser.add_argument("--run-tool", help="Execute one registered tool locally and exit")
    parser.add_argument("--args", default="{}", help="JSON object of arguments for --run-tool")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client: Any | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    registry = build_default_registry()

    if args.run_tool:
        try:
            payload = json.loads(args.args)
        except json.JSONDecodeError as exc:
            print(f"Invalid --args JSON: {exc}", file=stderr)
            return 2
        result = registry.execute(args.run_tool, payload)
        print(json.dumps(result, indent=2), file=stdout)
        return 0 if result.get("ok") else 1

    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("Provide a prompt, or use --run-tool.", file=stderr)
        return 2

    settings = load_settings(model_override=args.model)
    if client is None:
        require_api_key(settings)
        from openai import OpenAI

        client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    agent_kwargs: dict[str, Any] = {
        "client": client,
        "registry": registry,
        "model": settings.model,
        "max_iterations": args.max_iterations,
    }
    if args.system_prompt:
        agent_kwargs["system_prompt"] = args.system_prompt

    agent = ToolAgent(**agent_kwargs)
    try:
        result = agent.run(prompt)
    except AgentLimitError as exc:
        print(str(exc), file=stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Request failed: {exc}", file=stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2), file=stdout)
    else:
        print(result.answer, file=stdout)
        if result.tool_trace:
            print(file=stdout)
            print(f"Tools used: {', '.join(item.name for item in result.tool_trace)}", file=stdout)
    return 0
