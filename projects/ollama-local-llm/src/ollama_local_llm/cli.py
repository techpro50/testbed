"""Command-line entry point for local Ollama chat, recommendations, and RAG."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from ollama_local_llm.client import DEFAULT_EMBED_MODEL, OllamaClient, OllamaError, load_model
from ollama_local_llm.rag import ask, build_index, load_index, save_index
from ollama_local_llm.recommend import main as recommend_main

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = PROJECT_ROOT / "sample_docs"
DEFAULT_INDEX = PROJECT_ROOT / ".ollama-rag-index.json"

CHAT_BANNER = "Ollama local chat  ·  /help for commands, /quit to exit"
HELP_TEXT = """Commands:
  /help           Show this help
  /model          Show the current chat model
  /model NAME     Switch models for later turns
  /ps             Show models currently loaded by Ollama
  /clear          Drop conversation history
  /quit, /exit    Leave the session"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ollama-local-llm",
        description="Local Ollama chat, VRAM-aware recommendations, and offline RAG.",
    )
    parser.add_argument("--host", help="Override OLLAMA_HOST")
    parser.add_argument("--model", help="Override OLLAMA_MODEL")

    subparsers = parser.add_subparsers(dest="command")

    chat = subparsers.add_parser("chat", help="Interactive streaming chat")
    chat.add_argument("prompt", nargs="*", help="Optional single-shot prompt")
    chat.add_argument("--system", dest="system_prompt", help="System prompt")
    chat.add_argument("--no-stream", action="store_true", help="Wait for the full reply")

    recommend = subparsers.add_parser("recommend", help="Recommend models for GPU VRAM")
    recommend.add_argument("--vram-gb", type=float, help="GPU memory in GiB")
    recommend.add_argument("--include-unfit", action="store_true")
    recommend.add_argument("--json", action="store_true")

    index = subparsers.add_parser("index", help="Build a local RAG index")
    index.add_argument(
        "--docs",
        type=Path,
        default=DEFAULT_DOCS,
        help="Directory or file of .md/.txt notes",
    )
    index.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="JSON index path")
    index.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)

    ask_parser = subparsers.add_parser("ask", help="Query the local RAG index")
    ask_parser.add_argument("question", nargs="+", help="Question to answer from local notes")
    ask_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ask_parser.add_argument("--top-k", type=int, default=4)
    ask_parser.add_argument("--embed-model", default=None)

    return parser


def main(
    argv: list[str] | None = None,
    *,
    client: Any | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
    detector: Callable[[], float | None] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    input_fn = input_fn or input
    _ = stdin

    command = args.command or "chat"
    if args.command is None:
        args.prompt = []
        args.system_prompt = None
        args.no_stream = False
    if command == "recommend":
        if args.command is None:
            args.vram_gb = None
            args.include_unfit = False
            args.json = False
        recommend_argv: list[str] = []
        if args.vram_gb is not None:
            recommend_argv.extend(["--vram-gb", str(args.vram_gb)])
        if args.include_unfit:
            recommend_argv.append("--include-unfit")
        if args.json:
            recommend_argv.append("--json")
        return recommend_main(recommend_argv, stdout=stdout, stderr=stderr, detector=detector)

    if client is None:
        client = OllamaClient(host=args.host, model=args.model)
    elif args.model:
        client.model = args.model

    try:
        if command == "index":
            return _run_index(args, client, stdout=stdout)
        if command == "ask":
            return _run_ask(args, client, stdout=stdout)
        return _run_chat(args, client, stdout=stdout, stderr=stderr, input_fn=input_fn)
    except (OllamaError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=stderr)
        return 1


def _run_index(args: argparse.Namespace, client: Any, *, stdout: TextIO) -> int:
    index = build_index(args.docs, client, embed_model=args.embed_model)
    save_index(index, args.index)
    print(
        f"Indexed {len(index['chunks'])} chunks from {args.docs} -> {args.index}",
        file=stdout,
    )
    return 0


def _run_ask(args: argparse.Namespace, client: Any, *, stdout: TextIO) -> int:
    question = " ".join(args.question).strip()
    index = load_index(args.index)
    result = ask(
        client,
        index,
        question,
        chat_model=getattr(client, "model", None),
        embed_model=args.embed_model,
        top_k=args.top_k,
    )
    print(result.formatted(), file=stdout)
    return 0


def _run_chat(
    args: argparse.Namespace,
    client: Any,
    *,
    stdout: TextIO,
    stderr: TextIO,
    input_fn: Callable[[str], str],
) -> int:
    history: list[dict[str, str]] = []
    system_prompt = getattr(args, "system_prompt", None)
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    prompt_parts = getattr(args, "prompt", None) or []
    stream = not getattr(args, "no_stream", False)
    if prompt_parts:
        return _complete_once(
            client,
            history,
            " ".join(prompt_parts).strip(),
            stream=stream,
            stdout=stdout,
            stderr=stderr,
        )

    print(CHAT_BANNER, file=stdout)
    print(f"Model: {client.model}  ·  Host: {getattr(client, 'host', 'local')}", file=stdout)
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
        if text in {"/quit", "/exit"}:
            print("Goodbye.", file=stdout)
            return 0
        if text == "/help":
            print(HELP_TEXT, file=stdout)
            continue
        if text == "/clear":
            history = [item for item in history if item["role"] == "system"]
            print("Conversation cleared.", file=stdout)
            continue
        if text == "/ps":
            _print_ps(client, stdout)
            continue
        if text == "/model" or text.startswith("/model "):
            _handle_model(client, text, stdout)
            continue
        if text.startswith("/"):
            print(f"Unknown command: {text}. Try /help.", file=stdout)
            continue

        try:
            print("ollama> ", end="", file=stdout, flush=True)
            _complete_once(
                client,
                history,
                text,
                stream=stream,
                stdout=stdout,
                stderr=stderr,
                already_prefixed=True,
            )
        except OllamaError as exc:
            print(file=stdout)
            print(str(exc), file=stderr)
    return 0


def _complete_once(
    client: Any,
    history: list[dict[str, str]],
    prompt: str,
    *,
    stream: bool,
    stdout: TextIO,
    stderr: TextIO,
    already_prefixed: bool = False,
) -> int:
    history.append({"role": "user", "content": prompt})
    try:
        result = client.chat(history, model=client.model, stream=stream)
        if stream:
            if not already_prefixed:
                print("ollama> ", end="", file=stdout, flush=True)
            pieces: list[str] = []
            for token in result:
                pieces.append(token)
                print(token, end="", file=stdout, flush=True)
            print(file=stdout)
            reply = "".join(pieces)
        else:
            reply = result if isinstance(result, str) else "".join(result)
            if already_prefixed:
                print(reply, file=stdout)
            else:
                print(f"ollama> {reply}", file=stdout)
    except Exception as exc:  # noqa: BLE001 - surface daemon errors to the terminal
        history.pop()
        print(f"Request failed: {exc}", file=stderr)
        return 1
    history.append({"role": "assistant", "content": reply})
    return 0


def _print_ps(client: Any, stdout: TextIO) -> None:
    running = client.ps()
    if not running:
        print("No models currently loaded.", file=stdout)
        return
    for item in running:
        name = item.get("name") or item.get("model") or "unknown"
        size_vram = item.get("size_vram")
        extra = f"  vram={size_vram}" if size_vram is not None else ""
        print(f"{name}{extra}", file=stdout)


def _handle_model(client: Any, text: str, stdout: TextIO) -> None:
    parts = text.split(maxsplit=1)
    if len(parts) == 1:
        print(f"Current model: {client.model}", file=stdout)
        return
    client.model = parts[1].strip() or load_model()
    print(f"Model set to {client.model}.", file=stdout)


__all__ = ["CHAT_BANNER", "HELP_TEXT", "build_parser", "main"]
