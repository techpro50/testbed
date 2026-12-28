# grok-tool-agent

A multi-step Grok agent that calls local tools through the OpenAI-compatible xAI chat completions API.

The model never executes code itself. It emits JSON-schema function calls; this process runs them, returns the results, and continues until Grok produces a final answer or the iteration guard stops the loop.

## Tools

| Name | Purpose |
| --- | --- |
| `calculate_subnet` | CIDR / subnet calculator (network, mask, hosts, usable range) |
| `estimate_transfer` | Data-rate, transfer-time, and HPC bandwidth estimator |
| `analyze_snippet` | Local JSON or text snippet analyzer |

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
python -m grok_tool_agent "What is the usable host range for 10.20.30.0/27?"
python -m grok_tool_agent --json "How long to copy 4 TiB at 200 Gbps with 4 streams?"
python -m grok_tool_agent --max-iterations 6 "Analyze this JSON: {\"vrf\":\"blue\",\"mtu\":9000}"
```

`--json` prints a structured result: final answer, iteration count, and the tool trace.

You can also invoke a tool without calling Grok:

```bash
python -m grok_tool_agent --run-tool calculate_subnet --args '{"cidr":"192.168.10.0/24"}'
```

## Safety

- Tools are allow-listed in a registry. Unknown names return an error payload.
- `analyze_snippet` inspects the provided text only. It does not read the filesystem.
- The agent loop stops after `--max-iterations` model turns (default 8).
- Tool arguments must be JSON objects that match the declared schema.

## Tests

```bash
pytest
```

The suite covers tool execution and a mocked tool-calling loop. No live API key is required.
