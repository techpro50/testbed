# grok-web-chat

A dark-themed streaming chat UI for Grok. The browser talks to a local Node/Express proxy over Server-Sent Events. `XAI_API_KEY` stays on the server and is never shipped to the client.

## Setup

```bash
npm install
export XAI_API_KEY=your_api_key_here
export GROK_MODEL=grok-3-mini
```

## Development

```bash
npm run dev
```

- UI: [http://localhost:5173](http://localhost:5173)
- API proxy: [http://localhost:8787](http://localhost:8787)

Vite proxies `/api` to the Express server.

## Production

```bash
npm run build
npm start
```

Then open [http://localhost:8787](http://localhost:8787). `npm run build` typechecks the client and server, builds the Vite bundle, and compiles the proxy.

## Features

- Streaming replies over SSE
- Model selector (`grok-3-mini`, `grok-3`, `grok-4`, plus `GROK_MODEL`)
- System-prompt presets: General, Solutions Architect, Network Troubleshooter, Code Reviewer
- Conversation clear
- Responsive layout for desktop and mobile

## API

`POST /api/chat`

```json
{
  "model": "grok-3-mini",
  "system": "You are a helpful assistant.",
  "messages": [{ "role": "user", "content": "Hello" }]
}
```

The response is `text/event-stream` with JSON payloads:

- `{ "type": "token", "content": "..." }`
- `{ "type": "done" }`
- `{ "type": "error", "message": "..." }`

`GET /api/health` reports whether a key is configured. It never returns the key.
