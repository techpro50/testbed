from __future__ import annotations

import json
from io import StringIO

from grok_net_analyzer.cli import main
from tests.conftest import SAMPLES, FakeClient


def test_dry_run_skips_api() -> None:
    stdout = StringIO()
    code = main(
        [str(SAMPLES / "edge-router-syslog.log"), "--dry-run"],
        stdout=stdout,
        stderr=StringIO(),
    )
    output = stdout.getvalue()
    assert code == 0
    assert "Interface flaps:" in output
    assert "BGP events:" in output
    assert "Grok analysis" not in output


def test_dry_run_json() -> None:
    stdout = StringIO()
    code = main(
        [str(SAMPLES / "gpu-hpc-health.log"), "--dry-run", "--json", "--kind", "hpc"],
        stdout=stdout,
        stderr=StringIO(),
    )
    payload = json.loads(stdout.getvalue())
    assert code == 0
    assert payload["kind"] == "hpc"
    assert payload["ecc_alerts"]
    assert payload["thermal_alerts"]


def test_mocked_grok_summary(monkeypatch) -> None:
    monkeypatch.setenv("GROK_MODEL", "grok-3-mini")
    client = FakeClient("Likely cause: Gi0/1 optic or cable.\n1. Check light levels.")
    stdout = StringIO()
    code = main(
        [str(SAMPLES / "edge-router-syslog.log")],
        client=client,
        stdout=stdout,
        stderr=StringIO(),
    )
    assert code == 0
    assert "Likely cause: Gi0/1 optic or cable." in stdout.getvalue()
    assert client.calls
    prompt = client.calls[0]["messages"][1]["content"]
    assert "Parsed findings:" in prompt
    assert "GigabitEthernet0/1" in prompt


def test_missing_file() -> None:
    stderr = StringIO()
    code = main(["/no/such/log.txt", "--dry-run"], stdout=StringIO(), stderr=stderr)
    assert code == 2
    assert "not found" in stderr.getvalue().lower()
