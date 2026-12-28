# Grok starter projects

A small collection of runnable Python and TypeScript starters that talk to Grok through the OpenAI-compatible xAI API.

All four projects use:

- Base URL: `https://api.x.ai/v1`
- API key: `XAI_API_KEY`
- Model: `GROK_MODEL` (defaults to `grok-3-mini`)

No project hardcodes secrets. Tests for the Python tools mock the API client and run offline.

## Projects

| Path | Language | What it is |
| --- | --- | --- |
| [`projects/grok-cli`](projects/grok-cli) | Python | Streaming terminal chat and single-shot prompt runner |
| [`projects/grok-tool-agent`](projects/grok-tool-agent) | Python | Multi-step tool-calling agent with a local tool registry |
| [`projects/grok-net-analyzer`](projects/grok-net-analyzer) | Python | Network / HPC log analyzer with deterministic pre-parsing |
| [`projects/grok-web-chat`](projects/grok-web-chat) | TypeScript | Dark-themed streaming web chat with a server-side API proxy |

## Prerequisites

- Python 3.10+
- Node.js 20+ and npm
- An xAI API key from [console.x.ai](https://console.x.ai)

```bash
cp .env.example .env
# edit .env and set XAI_API_KEY
export XAI_API_KEY=your_api_key_here
export GROK_MODEL=grok-3-mini
```

Each project also reads a local `.env` file when `python-dotenv` or the Node process environment is available. Keep real keys out of git.

## Quickstart

### grok-cli

```bash
cd projects/grok-cli
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m grok_cli
python -m grok_cli "Summarize BGP graceful restart in two sentences."
pytest
```

Interactive commands: `/clear`, `/model [name]`, `/help`, `/quit`.

### grok-tool-agent

```bash
cd projects/grok-tool-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m grok_tool_agent "How long to move 2 TiB over 100 Gbps with 8 parallel streams?"
pytest
```

### grok-net-analyzer

```bash
cd projects/grok-net-analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m grok_net_analyzer samples/edge-router-syslog.log --dry-run
python -m grok_net_analyzer samples/gpu-hpc-health.log
pytest
```

`--dry-run` prints parsed findings and skips the API call.

### grok-web-chat

```bash
cd projects/grok-web-chat
npm install
npm run build
XAI_API_KEY=your_api_key_here npm start
```

Open `http://localhost:8787`. For local development with hot reload:

```bash
npm run dev
```

The Vite UI is on `http://localhost:5173` and proxies `/api` to the Node server.

## Architecture notes

```
                    ┌─────────────────────────┐
                    │  xAI API                │
                    │  https://api.x.ai/v1    │
                    └───────────▲─────────────┘
                                │ OpenAI-compatible
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
   grok-cli              grok-tool-agent       grok-net-analyzer
   streaming chat        tool loop + registry  parse locally, then Grok
          │
   grok-web-chat
   browser ──SSE──► Node proxy ──► xAI
                    (API key stays on the server)
```

- **Shared contract.** Every client builds an OpenAI SDK (or `fetch`) request against `https://api.x.ai/v1` and reads `XAI_API_KEY` / `GROK_MODEL` from the environment.
- **grok-cli.** Keeps conversation history in memory, streams tokens to the terminal, and handles `/clear` and `/model` without restarting the process.
- **grok-tool-agent.** Registers JSON-schema tools, executes them locally, and loops until Grok returns a final answer or the iteration guard trips. Output can be printed as structured JSON.
- **grok-net-analyzer.** Counts errors, interface flaps, BGP/OSPF events, and thermal/ECC alerts before any model call. Grok receives that structured summary plus a trimmed log excerpt and returns a root-cause narrative and remediation checklist.
- **grok-web-chat.** The browser never sees `XAI_API_KEY`. The Express server streams Server-Sent Events to the UI.

## Offline verification

Python suites mock the OpenAI client, so they pass without a live key:

```bash
(cd projects/grok-cli && pytest)
(cd projects/grok-tool-agent && pytest)
(cd projects/grok-net-analyzer && pytest)
(cd projects/grok-web-chat && npm run build)
```

## License

Use these starters as a base for your own Grok experiments. Add a license file if you plan to redistribute.
