"""Deterministic pre-parsing for network, firewall, and HPC logs."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

ERROR_RE = re.compile(
    r"(%[A-Z0-9_]+-[0-3]-|\berror\b|\bfail(?:ed|ure)?\b|\bcritical\b|\bdown\b|"
    r"Xid\b|fallen off the bus|CANCELLED|not responding)",
    re.IGNORECASE,
)
WARNING_RE = re.compile(
    r"(%[A-Z0-9_]+-4-|\bwarn(?:ing)?\b|\bdeny\b|\bdenied\b|\bthrottle\b)",
    re.IGNORECASE,
)
IFACE_RE = re.compile(
    r"(?:Interface|interface|port)\s+(?P<iface>[A-Za-z]+[\w./:-]*\d[\w./:-]*)"
    r".{0,80}?(?:changed state to|is)\s+(?P<state>up|down|admin up|admin down)",
    re.IGNORECASE,
)
IFACE_ALT_RE = re.compile(
    r"(?P<iface>(?:GigabitEthernet|Ethernet|TenGigabitEthernet|Eth|Gi|Te)[\w./:-]+)"
    r".{0,40}?(?P<state>LINK_FAILURE|ERROR_DISABLED|down|up)",
    re.IGNORECASE,
)
BGP_RE = re.compile(r"%BGP-|bgp[- ].{0,40}(neighbor|adj)", re.IGNORECASE)
OSPF_RE = re.compile(r"%OSPF-|ospf[- ].{0,40}(nbr|neighbor|adj)", re.IGNORECASE)
THERMAL_RE = re.compile(
    r"(thermal|THERMAL_THROTTLE|THERMAL WARNING|temperature\s+\d+C|inlet temp|outlet temp)",
    re.IGNORECASE,
)
ECC_RE = re.compile(r"(\bECC\b|uncorrectable|Xid\s*48|DBE)", re.IGNORECASE)
HOST_RE = re.compile(
    r"\b(?P<host>(?:edge-rtr|sw-leaf|sw-spine|fw-edge|gpu-node|login)-\d+|[A-Za-z][\w.-]*-\d+)\b"
)
TEMP_RE = re.compile(r"temperature\s+(?P<temp>\d+)C", re.IGNORECASE)


@dataclass
class ParsedFindings:
    source: str
    kind: str
    line_count: int
    error_count: int
    warning_count: int
    interface_flaps: list[dict[str, Any]] = field(default_factory=list)
    bgp_events: list[str] = field(default_factory=list)
    ospf_events: list[str] = field(default_factory=list)
    thermal_alerts: list[str] = field(default_factory=list)
    ecc_alerts: list[str] = field(default_factory=list)
    hosts: dict[str, int] = field(default_factory=dict)
    sample_errors: list[str] = field(default_factory=list)
    excerpt: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_kind(text: str, hinted: str = "auto") -> str:
    if hinted and hinted != "auto":
        return hinted
    lowered = text.lower()
    if any(token in lowered for token in ("nvidia-smi", "slurm", "ecc", "xid", "gpu-node")):
        return "hpc"
    if "%asa-" in lowered or "access-group" in lowered:
        return "firewall"
    if any(token in lowered for token in ("%bgp-", "%ospf-", "%link-3-updown", "ethport")):
        return "network"
    return "syslog"


def parse_log(
    text: str,
    *,
    source: str = "<memory>",
    kind: str = "auto",
    max_excerpt: int = 80,
) -> ParsedFindings:
    lines = [line.rstrip("\n") for line in text.splitlines() if line.strip()]
    resolved_kind = detect_kind(text, kind)

    error_lines = [line for line in lines if ERROR_RE.search(line)]
    warning_lines = [line for line in lines if WARNING_RE.search(line)]
    flaps = _collect_flaps(lines)
    bgp_events = [line for line in lines if BGP_RE.search(line)]
    ospf_events = [line for line in lines if OSPF_RE.search(line)]
    thermal_alerts = [line for line in lines if THERMAL_RE.search(line)]
    ecc_alerts = [line for line in lines if ECC_RE.search(line)]
    hosts = Counter()
    for line in lines:
        match = HOST_RE.search(line)
        if match:
            hosts[match.group("host")] += 1

    excerpt = _select_excerpt(lines, error_lines + bgp_events + thermal_alerts + ecc_alerts, max_excerpt)

    return ParsedFindings(
        source=source,
        kind=resolved_kind,
        line_count=len(lines),
        error_count=len(error_lines),
        warning_count=len(warning_lines),
        interface_flaps=flaps,
        bgp_events=bgp_events[:40],
        ospf_events=ospf_events[:40],
        thermal_alerts=thermal_alerts[:40],
        ecc_alerts=ecc_alerts[:40],
        hosts=dict(hosts.most_common(12)),
        sample_errors=error_lines[:12],
        excerpt=excerpt,
    )


def parse_path(path: str | Path, *, kind: str = "auto", max_excerpt: int = 80) -> ParsedFindings:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return parse_log(text, source=str(file_path), kind=kind, max_excerpt=max_excerpt)


def _collect_flaps(lines: Iterable[str]) -> list[dict[str, Any]]:
    transitions: dict[str, list[str]] = {}
    for line in lines:
        match = IFACE_RE.search(line) or IFACE_ALT_RE.search(line)
        if not match:
            continue
        iface = match.group("iface")
        state = match.group("state").lower()
        if state in {"admin up", "admin down"}:
            continue
        if "down" in state:
            state = "down"
        elif "up" in state:
            state = "up"
        transitions.setdefault(iface, []).append(state)

    flaps: list[dict[str, Any]] = []
    for iface, states in transitions.items():
        changes = sum(1 for prev, curr in zip(states, states[1:]) if prev != curr)
        down_events = sum(1 for state in states if state == "down")
        if changes >= 2 or down_events >= 2:
            flaps.append(
                {
                    "interface": iface,
                    "transitions": len(states),
                    "state_changes": changes,
                    "down_events": down_events,
                    "states": states,
                }
            )
    flaps.sort(key=lambda item: item["down_events"], reverse=True)
    return flaps


def _select_excerpt(lines: list[str], interesting: list[str], max_excerpt: int) -> list[str]:
    if max_excerpt <= 0:
        return []
    selected: list[str] = []
    seen: set[str] = set()
    for line in interesting:
        if line not in seen:
            selected.append(line)
            seen.add(line)
        if len(selected) >= max_excerpt:
            return selected
    for line in lines:
        if line not in seen:
            selected.append(line)
            seen.add(line)
        if len(selected) >= max_excerpt:
            break
    return selected
