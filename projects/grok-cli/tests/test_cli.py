from __future__ import annotations

from io import StringIO

from grok_cli.cli import main
from grok_cli.config import load_settings
from tests.conftest import FakeClient


def test_single_shot_streams_to_stdout(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    stdout = StringIO()
    stderr = StringIO()
    client = FakeClient(["Subnet", " looks", " healthy."])

    code = main(
        ["Check", "the", "uplink"],
        client=client,
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 0
    assert stdout.getvalue() == "Subnet looks healthy.\n"
    assert client.calls[0]["messages"][-1]["content"] == "Check the uplink"


def test_single_shot_no_stream(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    stdout = StringIO()
    client = FakeClient(["Done"])

    code = main(["--no-stream", "Ping"], client=client, stdout=stdout, stderr=StringIO())
    assert code == 0
    assert "Done" in stdout.getvalue()
    assert client.calls[0]["stream"] is False


def test_interactive_clear_model_and_quit(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    stdout = StringIO()
    client = FakeClient(["ack"])
    lines = iter(["hello", "/model grok-3", "/clear", "/quit"])

    code = main(
        [],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
        input_fn=lambda _prompt: next(lines),
    )

    output = stdout.getvalue()
    assert code == 0
    assert "ack" in output
    assert "Model set to grok-3." in output
    assert "Conversation cleared." in output
    assert "Goodbye." in output
    assert client.calls[0]["model"] == "grok-3-mini"


def test_stdin_prompt(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    stdout = StringIO()
    client = FakeClient(["from stdin"])

    code = main(
        ["--stdin"],
        client=client,
        stdin=StringIO("What is a VRF?\n"),
        stdout=stdout,
        stderr=StringIO(),
    )

    assert code == 0
    assert stdout.getvalue() == "from stdin\n"
    assert client.calls[0]["messages"][-1]["content"] == "What is a VRF?"


def test_load_settings_defaults(monkeypatch) -> None:
    monkeypatch.delenv("GROK_MODEL", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    settings = load_settings()
    assert settings.model == "grok-3-mini"
    assert settings.base_url == "https://api.x.ai/v1"
    assert settings.has_api_key is False
