from __future__ import annotations

import json

from grok_tool_agent.cli import main
from grok_tool_agent.tools.registry import build_default_registry
from grok_tool_agent.tools.snippet import analyze_snippet
from grok_tool_agent.tools.subnet import calculate_subnet
from grok_tool_agent.tools.transfer import estimate_transfer
from io import StringIO


def test_calculate_subnet_ipv4() -> None:
    result = calculate_subnet("192.168.10.0/24")
    assert result["network_address"] == "192.168.10.0"
    assert result["broadcast_address"] == "192.168.10.255"
    assert result["netmask"] == "255.255.255.0"
    assert result["usable_hosts"] == 254
    assert result["first_host"] == "192.168.10.1"
    assert result["last_host"] == "192.168.10.254"


def test_calculate_subnet_slash_31() -> None:
    result = calculate_subnet("10.0.0.0/31")
    assert result["usable_hosts"] == 2
    assert result["first_host"] == "10.0.0.0"
    assert result["last_host"] == "10.0.0.1"


def test_estimate_transfer_one_gib_at_one_gbps() -> None:
    result = estimate_transfer("1GiB", "1Gbps")
    expected = (1024**3 * 8) / 1_000_000_000
    assert abs(result["transfer_seconds"] - expected) < 1e-9
    assert result["parallel_streams"] == 1


def test_estimate_transfer_parallel_streams() -> None:
    single = estimate_transfer("2TiB", "100Gbps")
    bonded = estimate_transfer("2TiB", "100Gbps", parallel_streams=8)
    assert abs(bonded["transfer_seconds"] * 8 - single["transfer_seconds"]) < 1e-6


def test_analyze_json_snippet() -> None:
    result = analyze_snippet('{"vrf":"blue","peers":[1,2,3]}')
    assert result["kind"] == "json"
    assert result["json"]["key_count"] == 2
    assert "vrf" in result["json"]["keys"]


def test_analyze_text_snippet() -> None:
    result = analyze_snippet("eth0 up\neth0 down\neth0 up")
    assert result["kind"] == "text"
    assert result["text"]["lines"] == 3
    assert result["text"]["words"] >= 6


def test_registry_unknown_tool_and_schemas() -> None:
    registry = build_default_registry()
    assert registry.names() == ["analyze_snippet", "calculate_subnet", "estimate_transfer"]
    specs = registry.openai_tools()
    assert all(spec["type"] == "function" for spec in specs)
    unknown = registry.execute("drop_tables", {})
    assert unknown["ok"] is False


def test_run_tool_cli() -> None:
    stdout = StringIO()
    code = main(
        ["--run-tool", "calculate_subnet", "--args", json.dumps({"cidr": "10.1.1.0/30"})],
        stdout=stdout,
        stderr=StringIO(),
    )
    payload = json.loads(stdout.getvalue())
    assert code == 0
    assert payload["ok"] is True
    assert payload["result"]["usable_hosts"] == 2
