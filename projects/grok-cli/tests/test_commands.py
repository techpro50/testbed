from __future__ import annotations

from grok_cli.commands import handle_command
from grok_cli.session import ChatSession
from tests.conftest import FakeClient


def _session() -> ChatSession:
    return ChatSession(FakeClient(["x"]), model="grok-3-mini", system_prompt="sys")


def test_plain_text_is_not_a_command() -> None:
    result = handle_command(_session(), "hello")
    assert result.handled is False


def test_clear_command() -> None:
    session = _session()
    list(session.complete("keep?", stream=True))
    result = handle_command(session, "/clear")
    assert result.handled is True
    assert session.history == []
    assert "cleared" in result.output.lower()


def test_model_show_and_set() -> None:
    session = _session()
    shown = handle_command(session, "/model")
    assert "grok-3-mini" in shown.output

    changed = handle_command(session, "/model grok-3")
    assert session.model == "grok-3"
    assert "grok-3" in changed.output


def test_quit_and_unknown() -> None:
    session = _session()
    quit_result = handle_command(session, "/quit")
    assert quit_result.should_exit is True

    unknown = handle_command(session, "/nope")
    assert unknown.handled is True
    assert "Unknown command" in unknown.output
