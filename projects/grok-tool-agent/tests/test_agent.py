from __future__ import annotations

import json
from io import StringIO

from grok_tool_agent.agent import AgentLimitError, ToolAgent
from grok_tool_agent.cli import main
from grok_tool_agent.tools.registry import build_default_registry
from tests.conftest import ScriptedClient, assistant_message, tool_call


def test_agent_executes_tool_then_answers() -> None:
    client = ScriptedClient(
        [
            assistant_message(
                tool_calls=[
                    tool_call("call_1", "calculate_subnet", json.dumps({"cidr": "10.0.0.0/24"}))
                ]
            ),
            assistant_message(content="10.0.0.0/24 has 254 usable hosts."),
        ]
    )
    agent = ToolAgent(client, build_default_registry(), model="grok-3-mini")
    result = agent.run("How many hosts in 10.0.0.0/24?")

    assert result.iterations == 2
    assert result.answer.startswith("10.0.0.0/24")
    assert result.tool_trace[0].name == "calculate_subnet"
    assert result.tool_trace[0].result["ok"] is True
    assert result.tool_trace[0].result["result"]["usable_hosts"] == 254
    assert client.calls[0]["tools"]
    follow_up = client.calls[1]["messages"]
    assert follow_up[-1]["role"] == "tool"
    assert follow_up[-2]["role"] == "assistant"


def test_agent_iteration_guard() -> None:
    looping = assistant_message(
        tool_calls=[tool_call("call_x", "analyze_snippet", json.dumps({"text": "hello"}))]
    )
    client = ScriptedClient([looping, looping, looping])
    agent = ToolAgent(
        client,
        build_default_registry(),
        model="grok-3-mini",
        max_iterations=3,
    )
    try:
        agent.run("keep going")
    except AgentLimitError as exc:
        assert "3 iterations" in str(exc)
    else:
        raise AssertionError("expected AgentLimitError")


def test_cli_json_output(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    client = ScriptedClient(
        [
            assistant_message(
                tool_calls=[
                    tool_call(
                        "call_2",
                        "estimate_transfer",
                        json.dumps({"size": "1GiB", "bandwidth": "1Gbps"}),
                    )
                ]
            ),
            assistant_message(content="About 8.6 seconds."),
        ]
    )
    stdout = StringIO()
    code = main(
        ["--json", "How long to send 1GiB at 1Gbps?"],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
    )
    payload = json.loads(stdout.getvalue())
    assert code == 0
    assert payload["answer"] == "About 8.6 seconds."
    assert payload["tool_trace"][0]["name"] == "estimate_transfer"
    assert payload["iterations"] == 2
