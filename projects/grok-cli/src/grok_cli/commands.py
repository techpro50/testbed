"""Interactive slash-command handling."""

from __future__ import annotations

from dataclasses import dataclass

from grok_cli.session import ChatSession

HELP_TEXT = """Commands:
  /help              Show this help
  /clear             Clear conversation history (system prompt stays)
  /model             Show the current model
  /model <name>      Switch the model for later turns
  /quit, /exit       Leave the session
"""


@dataclass(frozen=True)
class CommandResult:
    handled: bool
    output: str = ""
    should_exit: bool = False


def handle_command(session: ChatSession, raw: str) -> CommandResult:
    text = raw.strip()
    if not text.startswith("/"):
        return CommandResult(handled=False)

    parts = text.split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in {"/quit", "/exit"}:
        return CommandResult(handled=True, output="Goodbye.", should_exit=True)
    if command == "/help":
        return CommandResult(handled=True, output=HELP_TEXT.rstrip())
    if command == "/clear":
        session.clear()
        return CommandResult(handled=True, output="Conversation cleared.")
    if command == "/model":
        if not argument:
            return CommandResult(handled=True, output=f"Current model: {session.model}")
        session.set_model(argument)
        return CommandResult(handled=True, output=f"Model set to {session.model}.")

    return CommandResult(handled=True, output=f"Unknown command: {command}. Type /help.")
