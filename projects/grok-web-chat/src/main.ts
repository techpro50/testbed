import "./style.css";
import { SYSTEM_PRESETS } from "./presets";
import { streamChat, type ChatTurn } from "./sse";

interface AppConfig {
  defaultModel: string;
  models: string[];
  configured: boolean;
}

const FALLBACK_CONFIG: AppConfig = {
  defaultModel: "grok-3-mini",
  models: ["grok-3-mini", "grok-3", "grok-4"],
  configured: false,
};

const state = {
  messages: [] as ChatTurn[],
  model: FALLBACK_CONFIG.defaultModel,
  presetId: SYSTEM_PRESETS[0]?.id ?? "general",
  busy: false,
  abort: null as AbortController | null,
};

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) {
  throw new Error("Missing #app root");
}

app.innerHTML = `
  <div class="shell">
    <header class="topbar">
      <div>
        <p class="eyebrow">xAI · OpenAI-compatible</p>
        <h1>Grok Web Chat</h1>
      </div>
      <div class="controls">
        <label>
          Model
          <select id="model"></select>
        </label>
        <label>
          Preset
          <select id="preset"></select>
        </label>
        <button type="button" id="clear" class="ghost">Clear</button>
      </div>
    </header>
    <p id="status" class="status"></p>
    <main id="transcript" class="transcript" aria-live="polite"></main>
    <form id="composer" class="composer">
      <textarea id="prompt" rows="3" placeholder="Ask Grok anything…" required></textarea>
      <button type="submit" id="send">Send</button>
    </form>
  </div>
`;

const modelSelect = must<HTMLSelectElement>("#model");
const presetSelect = must<HTMLSelectElement>("#preset");
const transcript = must<HTMLElement>("#transcript");
const statusEl = must<HTMLElement>("#status");
const form = must<HTMLFormElement>("#composer");
const promptEl = must<HTMLTextAreaElement>("#prompt");
const sendBtn = must<HTMLButtonElement>("#send");
const clearBtn = must<HTMLButtonElement>("#clear");

for (const preset of SYSTEM_PRESETS) {
  const option = document.createElement("option");
  option.value = preset.id;
  option.textContent = preset.label;
  presetSelect.append(option);
}

modelSelect.addEventListener("change", () => {
  state.model = modelSelect.value;
});
presetSelect.addEventListener("change", () => {
  state.presetId = presetSelect.value;
});
clearBtn.addEventListener("click", () => {
  state.abort?.abort();
  state.messages = [];
  state.busy = false;
  render();
  setStatus("Conversation cleared.");
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendPrompt();
});

promptEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    void sendPrompt();
  }
});

void boot();

async function boot(): Promise<void> {
  const config = await loadConfig();
  state.model = config.defaultModel;
  modelSelect.replaceChildren();
  for (const model of config.models) {
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    modelSelect.append(option);
  }
  modelSelect.value = state.model;
  presetSelect.value = state.presetId;
  if (!config.configured) {
    setStatus("Server is missing XAI_API_KEY. Chat requests will fail until it is set.");
  } else {
    setStatus("Ready. Streaming through the local proxy.");
  }
  render();
}

async function loadConfig(): Promise<AppConfig> {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) {
      return FALLBACK_CONFIG;
    }
    return (await response.json()) as AppConfig;
  } catch {
    return FALLBACK_CONFIG;
  }
}

async function sendPrompt(): Promise<void> {
  const text = promptEl.value.trim();
  if (!text || state.busy) {
    return;
  }

  state.busy = true;
  promptEl.value = "";
  state.messages.push({ role: "user", content: text });
  const assistant: ChatTurn = { role: "assistant", content: "" };
  state.messages.push(assistant);
  render();
  setStatus("Streaming…");
  sendBtn.disabled = true;

  const preset = SYSTEM_PRESETS.find((item) => item.id === state.presetId) ?? SYSTEM_PRESETS[0];
  state.abort = new AbortController();

  try {
    await streamChat(
      {
        model: state.model,
        system: preset?.prompt ?? SYSTEM_PRESETS[0].prompt,
        messages: state.messages.filter((item) => item !== assistant),
      },
      {
        onToken: (token) => {
          assistant.content += token;
          render();
        },
        onDone: () => {
          setStatus("Ready.");
        },
        onError: (message) => {
          assistant.content = assistant.content || `Error: ${message}`;
          setStatus(message);
          render();
        },
      },
      state.abort.signal,
    );
  } catch (error) {
    if ((error as Error).name !== "AbortError") {
      const message = error instanceof Error ? error.message : "Request failed";
      assistant.content = assistant.content || `Error: ${message}`;
      setStatus(message);
    }
  } finally {
    state.busy = false;
    state.abort = null;
    sendBtn.disabled = false;
    render();
    promptEl.focus();
  }
}

function render(): void {
  if (state.messages.length === 0) {
    transcript.innerHTML = `<div class="empty">Start a conversation. Tokens stream in as Grok generates them.</div>`;
    return;
  }

  transcript.replaceChildren();
  for (const message of state.messages) {
    const bubble = document.createElement("article");
    bubble.className = `bubble ${message.role}`;
    const label = document.createElement("span");
    label.className = "role";
    label.textContent = message.role === "user" ? "You" : "Grok";
    const body = document.createElement("p");
    body.textContent = message.content || (state.busy && message.role === "assistant" ? "…" : "");
    bubble.append(label, body);
    transcript.append(bubble);
  }
  transcript.scrollTop = transcript.scrollHeight;
}

function setStatus(text: string): void {
  statusEl.textContent = text;
}

function must<T extends Element>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) {
    throw new Error(`Missing element ${selector}`);
  }
  return node;
}
