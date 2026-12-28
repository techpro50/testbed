from __future__ import annotations

from grok_net_analyzer.parser import detect_kind, parse_path
from tests.conftest import SAMPLES


def test_edge_router_detects_flaps_bgp_and_ospf() -> None:
    findings = parse_path(SAMPLES / "edge-router-syslog.log")
    assert findings.kind == "network"
    assert findings.line_count > 10
    assert findings.error_count >= 4
    assert findings.bgp_events
    assert findings.ospf_events
    assert findings.interface_flaps
    flap = findings.interface_flaps[0]
    assert "GigabitEthernet0/1" in flap["interface"]
    assert flap["down_events"] >= 2


def test_firewall_and_switch_sample() -> None:
    findings = parse_path(SAMPLES / "switch-firewall.log")
    assert findings.kind in {"firewall", "network"}
    assert findings.warning_count >= 1
    assert findings.bgp_events
    assert any("Ethernet1/17" in flap["interface"] for flap in findings.interface_flaps)


def test_hpc_thermal_and_ecc() -> None:
    findings = parse_path(SAMPLES / "gpu-hpc-health.log", kind="hpc")
    assert findings.kind == "hpc"
    assert findings.thermal_alerts
    assert findings.ecc_alerts
    assert findings.error_count >= 3
    assert "gpu-node-07" in findings.hosts


def test_detect_kind_auto() -> None:
    text = (SAMPLES / "gpu-hpc-health.log").read_text(encoding="utf-8")
    assert detect_kind(text) == "hpc"
