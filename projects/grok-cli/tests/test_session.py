from __future__ import annotations

from grok_cli.session import ChatSession
from tests.conftest import FakeClient


def test_stream_accumulates_history() -> None:
    client = FakeClient(["Hi", " there"])
    session = ChatSession(client, model="grok-3-mini", system_prompt="Be brief.")

    tokens = list(session.complete("Hello", stream=True))

    assert tokens == ["Hi", " there"]
    assert session.history == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    assert client.calls[0]["stream"] is True
    assert client.calls[0]["model"] == "grok-3-mini"
    assert client.calls[0]["messages"][0] == {"role": "system", "content": "Be brief."}


def test_non_stream_completion() -> None:
    client = FakeClient(["Full reply"])
    session = ChatSession(client, model="grok-3-mini")

    reply = session.complete("Ping", stream=False)

    assert reply == "Full reply"
    assert client.calls[0]["stream"] is False
    assert session.history[-1]["content"] == "Full reply"


def test_clear_keeps_system_prompt() -> None:
    client = FakeClient(["ok"])
    session = ChatSession(client, model="grok-3-mini", system_prompt="Stay in character.")
    list(session.complete("one", stream=True))
    session.clear()

    assert session.history == []
    assert session.messages() == [{"role": "system", "content": "Stay in character."}]


def test_set_model_rejects_blank() -> None:
    session = ChatSession(FakeClient(), model="grok-3-mini")
    try:
        session.set_model("  ")
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError")
