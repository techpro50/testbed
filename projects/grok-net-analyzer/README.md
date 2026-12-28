# grok-net-analyzer

CLI that inspects syslog, switch/router/firewall logs, and GPU/HPC cluster health logs.

The analyzer first runs **deterministic pre-parsing**:

- error and warning counts
- interface flaps
- BGP and OSPF events
- thermal and ECC alerts

It then sends a structured prompt to Grok (`https://api.x.ai/v1`) for a root-cause summary and a remediation checklist. Use `--dry-run` to preview parsed findings without calling the API.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export XAI_API_KEY=your_api_key_here
export GROK_MODEL=grok-3-mini
```

## Usage

```bash
python -m grok_net_analyzer samples/edge-router-syslog.log --dry-run
python -m grok_net_analyzer samples/switch-firewall.log --kind firewall
python -m grok_net_analyzer samples/gpu-hpc-health.log --json
```

| Flag | Meaning |
| --- | --- |
| `--kind auto\|syslog\|network\|firewall\|hpc` | Hint for the parser and the Grok prompt |
| `--dry-run` | Print parsed findings only |
| `--json` | Emit machine-readable output |
| `--max-excerpt N` | Limit the log excerpt sent to Grok (default 80 lines) |
| `--model NAME` | Override `GROK_MODEL` |

Sample files under `samples/` are anonymized and safe to share.

## Tests

```bash
pytest
```

Parser and CLI tests run offline. The Grok summarizer is mocked.
