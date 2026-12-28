export const DEFAULT_BASE_URL = "https://api.x.ai/v1";
export const DEFAULT_MODEL = "grok-3-mini";
export const DEFAULT_PORT = 8787;

export const KNOWN_MODELS = ["grok-3-mini", "grok-3", "grok-4", "grok-4-latest"] as const;

export function getApiKey(): string {
  return (process.env.XAI_API_KEY ?? "").trim();
}

export function getDefaultModel(): string {
  const model = (process.env.GROK_MODEL ?? DEFAULT_MODEL).trim();
  return model || DEFAULT_MODEL;
}

export function hasApiKey(): boolean {
  const key = getApiKey();
  return Boolean(key) && key !== "your_api_key_here";
}

export function getPort(): number {
  const raw = process.env.PORT ?? String(DEFAULT_PORT);
  const port = Number.parseInt(raw, 10);
  return Number.isFinite(port) ? port : DEFAULT_PORT;
}
