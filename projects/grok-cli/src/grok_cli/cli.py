"""Command-line entry point for grok-cli."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from typing import Any, TextIO

from grok_cli.client import create_client
from grok_cli.commands import HELP_TEXT, handle_command
from grok_cli.config import Settings, load_settings, require_api_key
from grok_cli.session import ChatSession

BANNER = "Grok CLI  ·  streaming chat  ·  /help for commands, /quit to exit"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-cli",
        description="Streaming Grok chat and single-shot prompt runner.",
    )
    parser.add_argument("prompt", nargs="*", help="Optional single-shot prompt")
    parser.add_argument("--system", dest="system_prompt", help="System prompt")
    parser.add_argument("--model", help="Override GROK_MODEL")
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Wait for the full completion instead of streaming tokens",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read a single-shot prompt from standard input",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client: Any | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    input_fn = input_fn or input

    settings = load_settings(model_override=args.model)
    if client is None:
        require_api_key(settings)
        client = create_client(settings)

    session = ChatSession(
        client=client,
        model=settings.model,
        system_prompt=args.system_prompt,
    )

    prompt = _resolve_prompt(args, stdin)
    if prompt is not None:
        return _run_once(session, prompt, stream=not args.no_stream, stdout=stdout, stderr=stderr)

    return _run_interactive(
        session,
        stream=not args.no_stream,
        stdout=stdout,
        stderr=stderr,
        input_fn=input_fn,
        settings=settings,
    )


def _resolve_prompt(args: argparse.Namespace, stdin: TextIO) -> str | None:
    if args.stdin:
        text = stdin.read().strip()
        return text or None
    if args.prompt:
        return " ".join(args.prompt).strip() or None
    return None


def _run_once(
    session: ChatSession,
    prompt: str,
    *,
    stream: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    try:
        _emit_reply(session, prompt, stream=stream, stdout=stdout)
    except Exception as exc:  # noqa: BLE001 - surface API errors to the terminal
        print(f"Request failed: {exc}", file=stderr)
        return 1
    return 0


def _run_interactive(
    session: ChatSession,
    *,
    stream: bool,
    stdout: TextIO,
    stderr: TextIO,
    input_fn: Callable[[str], str],
    settings: Settings,
) -> int:
    print(BANNER, file=stdout)
    print(f"Model: {session.model}  ·  API: {settings.base_url}", file=stdout)
    print(file=stdout)

    while True:
        try:
            raw = input_fn("you> ")
        except (EOFError, KeyboardInterrupt):
            print(file=stdout)
            print("Goodbye.", file=stdout)
            return 0

        text = raw.strip()
        if not text:
            continue

        result = handle_command(session, text)
        if result.handled:
            if result.output:
                print(result.output, file=stdout)
            if result.should_exit:
                return 0
            continue

        try:
            print("grok> ", end="", file=stdout, flush=True)
            _emit_reply(session, text, stream=stream, stdout=stdout, already_prefixed=True)
        except Exception as exc:  # noqa: BLE001
            print(file=stdout)
            print(f"Request failed: {exc}", file=stderr)
    return 0


def _emit_reply(
    session: ChatSession,
    prompt: str,
    *,
    stream: bool,
    stdout: TextIO,
    already_prefixed: bool = False,
) -> None:
    if not already_prefixed and not stream:
        print("grok> ", end="", file=stdout, flush=True)

    result = session.complete(prompt, stream=stream)
    if stream:
        assert not isinstance(result, str)
        for token in result:
            print(token, end="", file=stdout, flush=True)
        print(file=stdout)
    else:
        print(result, file=stdout)


# Re-export for tests that inspect help text via the CLI module.
__all__ = ["BANNER", "HELP_TEXT", "build_parser", "main"]
