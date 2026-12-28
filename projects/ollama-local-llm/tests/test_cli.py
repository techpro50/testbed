from __future__ import annotations

from io import StringIO
from pathlib import Path

from ollama_local_llm.cli import main
from tests.conftest import FakeClient

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"


def test_chat_single_shot_streams_to_stdout() -> None:
    stdout = StringIO()
    client = FakeClient(["GPU", " is", " ready."])
    code = main(
        ["chat", "Is", "the", "GPU", "ready?"],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
    )
    assert code == 0
    assert stdout.getvalue() == "ollama> GPU is ready.\n"
    assert client.chat_calls[0]["messages"][-1]["content"] == "Is the GPU ready?"
    assert client.chat_calls[0]["stream"] is True


def test_interactive_model_ps_clear_and_quit() -> None:
    stdout = StringIO()
    client = FakeClient(["ack"])
    lines = iter(["hello", "/model llama3.2:3b", "/ps", "/clear", "/quit"])
    code = main(
        ["chat"],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
        input_fn=lambda _prompt: next(lines),
    )
    output = stdout.getvalue()
    assert code == 0
    assert "ack" in output
    assert "Model set to llama3.2:3b." in output
    assert "vram=" in output
    assert "Conversation cleared." in output
    assert "Goodbye." in output
    assert client.chat_calls[0]["model"] == "qwen2.5:7b-instruct-q4_K_M"


def test_recommend_subcommand() -> None:
    stdout = StringIO()
    code = main(
        ["recommend", "--vram-gb", "8"],
        stdout=stdout,
        stderr=StringIO(),
        detector=lambda: 24.0,
    )
    assert code == 0
    text = stdout.getvalue()
    assert "Source: flag" in text
    assert "qwen2.5:7b-instruct-q4_K_M" in text
    assert "nomic-embed-text" in text


def test_index_and_ask_round_trip(tmp_path: Path) -> None:
    client = FakeClient(tokens=["Keep 7B models at 4096 context [1]."])
    index_path = tmp_path / "rag.json"
    stdout = StringIO()
    code = main(
        ["index", "--docs", str(SAMPLE_DOCS), "--index", str(index_path)],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
    )
    assert code == 0
    assert index_path.is_file()
    assert "Indexed" in stdout.getvalue()

    ask_out = StringIO()
    code = main(
        ["ask", "--index", str(index_path), "What", "context", "should", "7B", "use?"],
        client=client,
        stdout=ask_out,
        stderr=StringIO(),
    )
    assert code == 0
    text = ask_out.getvalue()
    assert "4096" in text
    assert "Citations:" in text


def test_ask_missing_index_returns_error(tmp_path: Path) -> None:
    stderr = StringIO()
    code = main(
        ["ask", "--index", str(tmp_path / "missing.json"), "hello"],
        client=FakeClient(),
        stdout=StringIO(),
        stderr=stderr,
    )
    assert code == 1
    assert "not found" in stderr.getvalue().lower()
