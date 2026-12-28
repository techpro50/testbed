"""Data-rate, transfer-time, and HPC bandwidth estimator."""

from __future__ import annotations

import re
from typing import Any

_SIZE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "pb": 1000**5,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "pib": 1024**5,
}

_RATE_UNITS = {
    "bps": 1,
    "kbps": 1000,
    "mbps": 1000**2,
    "gbps": 1000**3,
    "tbps": 1000**4,
    "kibps": 1024,
    "mibps": 1024**2,
    "gibps": 1024**3,
}

_SIZE_RE = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[kmgtp]?i?b)\s*$",
    re.IGNORECASE,
)
_RATE_RE = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[kmgt]?i?bps)\s*$",
    re.IGNORECASE,
)


def parse_size_bytes(size: str | int | float) -> float:
    if isinstance(size, (int, float)):
        if size < 0:
            raise ValueError("size must be non-negative")
        return float(size)
    match = _SIZE_RE.match(str(size))
    if not match:
        raise ValueError(
            "size must be a byte count or a string such as 512MiB, 10GB, or 2TiB"
        )
    unit = match.group("unit").lower()
    return float(match.group("value")) * _SIZE_UNITS[unit]


def parse_rate_bps(bandwidth: str | int | float) -> float:
    if isinstance(bandwidth, (int, float)):
        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        return float(bandwidth)
    match = _RATE_RE.match(str(bandwidth))
    if not match:
        raise ValueError(
            "bandwidth must be a bit/s count or a string such as 100Mbps or 400Gbps"
        )
    unit = match.group("unit").lower()
    value = float(match.group("value")) * _RATE_UNITS[unit]
    if value <= 0:
        raise ValueError("bandwidth must be positive")
    return value


def estimate_transfer(
    size: str | int | float,
    bandwidth: str | int | float,
    overhead_percent: float = 0.0,
    parallel_streams: int = 1,
    efficiency: float = 1.0,
) -> dict[str, Any]:
    """Estimate transfer time for a payload over a link or parallel HPC fabric."""
    size_bytes = parse_size_bytes(size)
    link_bps = parse_rate_bps(bandwidth)

    if overhead_percent < 0 or overhead_percent >= 100:
        raise ValueError("overhead_percent must be in [0, 100)")
    if parallel_streams < 1:
        raise ValueError("parallel_streams must be >= 1")
    if efficiency <= 0 or efficiency > 1:
        raise ValueError("efficiency must be in (0, 1]")

    payload_bits = size_bytes * 8.0
    effective_bps = link_bps * parallel_streams * efficiency * (1.0 - overhead_percent / 100.0)
    seconds = payload_bits / effective_bps if effective_bps else float("inf")

    return {
        "size_bytes": size_bytes,
        "size_human": _human_bytes(size_bytes),
        "bandwidth_bps_per_stream": link_bps,
        "parallel_streams": parallel_streams,
        "efficiency": efficiency,
        "overhead_percent": overhead_percent,
        "effective_bps": effective_bps,
        "effective_human": _human_rate(effective_bps),
        "transfer_seconds": seconds,
        "transfer_human": _human_duration(seconds),
        "notes": (
            "Times assume a constant effective rate. Protocol overhead and "
            "congestion can be modeled with overhead_percent and efficiency."
        ),
    }


def _human_bytes(num: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    value = float(num)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num:.2f} B"


def _human_rate(bps: float) -> str:
    units = ["bps", "Kbps", "Mbps", "Gbps", "Tbps"]
    value = float(bps)
    for unit in units:
        if value < 1000 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1000
    return f"{bps:.2f} bps"


def _human_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.2f} ms"
    if seconds < 60:
        return f"{seconds:.2f} s"
    if seconds < 3600:
        minutes, rem = divmod(seconds, 60)
        return f"{int(minutes)} min {rem:.1f} s"
    hours, rem = divmod(seconds, 3600)
    minutes = rem / 60
    return f"{int(hours)} h {minutes:.1f} min"


ESTIMATE_TRANSFER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "size": {
            "type": "string",
            "description": "Payload size as bytes or a human string such as 10GiB or 2TB",
        },
        "bandwidth": {
            "type": "string",
            "description": "Per-stream bandwidth such as 100Gbps or 25Gbps",
        },
        "overhead_percent": {
            "type": "number",
            "description": "Protocol or filesystem overhead as a percent of the link, default 0",
        },
        "parallel_streams": {
            "type": "integer",
            "description": "Number of parallel flows or NICs, default 1",
        },
        "efficiency": {
            "type": "number",
            "description": "Achieved fraction of line rate in (0, 1], default 1.0",
        },
    },
    "required": ["size", "bandwidth"],
    "additionalProperties": False,
}
