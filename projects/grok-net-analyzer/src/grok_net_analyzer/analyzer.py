"""Build the Grok prompt and request a root-cause summary."""

from __future__ import annotations

import json
from typing import Any

from grok_net_analyzer.parser import ParsedFindings

SYSTEM_PROMPT = """You are a senior network and HPC reliability engineer.
You receive deterministic parser findings plus a trimmed log excerpt.
Write a root-cause summary and a practical remediation checklist.
Stay grounded in the evidence. Call out uncertainty. Do not invent devices or counters."""


def build_user_prompt(findings: ParsedFindings) -> str:
    payload = findings.to_dict()
    excerpt = payload.pop("excerpt")
    return (
        "Analyze the following infrastructure incident evidence.\n\n"
        "Return:\n"
        "1. Root-cause summary (short paragraphs)\n"
        "2. Timeline of the most important events\n"
        "3. Remediation checklist (numbered, concrete)\n"
        "4. Follow-up data to collect\n\n"
        f"Parsed findings:\n{json.dumps(payload, indent=2)}\n\n"
        "Log excerpt:\n" + "\n".join(excerpt)
    )


def summarize_with_grok(client: Any, findings: ParsedFindings, model: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(findings)},
        ],
        stream=False,
    )
    return response.choices[0].message.content or ""


def format_findings_text(findings: ParsedFindings) -> str:
    lines = [
        f"Source: {findings.source}",
        f"Kind: {findings.kind}",
        f"Lines: {findings.line_count}",
        f"Errors: {findings.error_count}",
        f"Warnings: {findings.warning_count}",
        f"Interface flaps: {len(findings.interface_flaps)}",
        f"BGP events: {len(findings.bgp_events)}",
        f"OSPF events: {len(findings.ospf_events)}",
        f"Thermal alerts: {len(findings.thermal_alerts)}",
        f"ECC alerts: {len(findings.ecc_alerts)}",
    ]
    if findings.interface_flaps:
        lines.append("Flapping interfaces:")
        for flap in findings.interface_flaps:
            lines.append(
                f"  - {flap['interface']}: {flap['down_events']} down events, "
                f"{flap['state_changes']} state changes"
            )
    if findings.hosts:
        top = ", ".join(f"{host} ({count})" for host, count in findings.hosts.items())
        lines.append(f"Hosts: {top}")
    if findings.sample_errors:
        lines.append("Sample errors:")
        lines.extend(f"  {item}" for item in findings.sample_errors[:6])
    return "\n".join(lines)
