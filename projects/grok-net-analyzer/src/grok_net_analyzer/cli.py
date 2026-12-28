"""CLI for the network / HPC log analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, TextIO

from grok_net_analyzer.analyzer import format_findings_text, summarize_with_grok
from grok_net_analyzer.config import load_settings, require_api_key
from grok_net_analyzer.parser import parse_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-net-analyzer",
        description="Parse infrastructure logs and ask Grok for root cause and remediation.",
    )
    parser.add_argument("logfile", help="Path to a syslog, network, firewall, or HPC log")
    parser.add_argument(
        "--kind",
        choices=["auto", "syslog", "network", "firewall", "hpc"],
        default="auto",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse only; skip the Grok API")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    parser.add_argument("--max-excerpt", type=int, default=80)
    parser.add_argument("--model", help="Override GROK_MODEL")
    return parser


def main(
    argv: list[str] | None = None,
    *,
    client: Any | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr

    try:
        findings = parse_path(args.logfile, kind=args.kind, max_excerpt=args.max_excerpt)
    except FileNotFoundError:
        print(f"Log file not found: {args.logfile}", file=stderr)
        return 2
    except OSError as exc:
        print(f"Could not read log file: {exc}", file=stderr)
        return 2

    if args.dry_run:
        _emit_findings(findings, json_mode=args.json, stdout=stdout)
        return 0

    settings = load_settings(model_override=args.model)
    if client is None:
        require_api_key(settings)
        from openai import OpenAI

        client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    try:
        summary = summarize_with_grok(client, findings, settings.model)
    except Exception as exc:  # noqa: BLE001
        print(f"Request failed: {exc}", file=stderr)
        return 1

    if args.json:
        payload = {
            "findings": findings.to_dict(),
            "model": settings.model,
            "summary": summary,
        }
        print(json.dumps(payload, indent=2), file=stdout)
    else:
        print(format_findings_text(findings), file=stdout)
        print(file=stdout)
        print("Grok analysis", file=stdout)
        print("-------------", file=stdout)
        print(summary, file=stdout)
    return 0


def _emit_findings(findings: Any, *, json_mode: bool, stdout: TextIO) -> None:
    if json_mode:
        print(json.dumps(findings.to_dict(), indent=2), file=stdout)
    else:
        print(format_findings_text(findings), file=stdout)
