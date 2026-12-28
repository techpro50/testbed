# grok-cli

Streaming interactive Grok chat and a single-shot prompt runner. The client uses the official `openai` Python SDK pointed at `https://api.x.ai/v1`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export XAI_API_KEY=your_api_key_here
export GROK_MODEL=grok-3-mini
```

You can also copy the repository `.env.example` to `.env` in this directory or the repo root.

## Usage

Interactive chat (streams tokens as they arrive):

```bash
python -m grok_cli
python -m grok_cli --system "You are a concise network engineer."
```

Single-shot prompt:

```bash
python -m grok_cli "Explain ECMP hashing in one paragraph."
python -m grok_cli --system "Answer in bullet points." "List three OSPF LSA types."
echo "What is a VXLAN VNI?" | python -m grok_cli --stdin
```

### Interactive commands

| Command | Effect |
| --- | --- |
| `/help` | Show commands |
| `/clear` | Drop conversation history and keep the system prompt |
| `/model` | Show the current model |
| `/model grok-3` | Switch models for later turns |
| `/quit` or `/exit` | Leave the session |

## Options

```
--system TEXT     System prompt
--model NAME      Override GROK_MODEL
--no-stream       Wait for the full completion
--stdin           Read the prompt from standard input
```

## Tests

Tests mock the OpenAI client, so they pass without a live API key:

```bash
pytest
```
