import { createReadStream, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import cors from "cors";
import dotenv from "dotenv";
import express, { type Request, type Response } from "express";
import OpenAI from "openai";
import {
  DEFAULT_BASE_URL,
  KNOWN_MODELS,
  getApiKey,
  getDefaultModel,
  getPort,
  hasApiKey,
} from "./config.js";

dotenv.config();
dotenv.config({ path: join(process.cwd(), "../../.env") });

const __dirname = dirname(fileURLToPath(import.meta.url));
const distDir = join(__dirname, "../dist");

type ChatRole = "system" | "user" | "assistant";

interface ChatMessage {
  role: ChatRole;
  content: string;
}

interface ChatRequestBody {
  model?: string;
  system?: string;
  messages?: ChatMessage[];
}

const app = express();
app.use(cors());
app.use(express.json({ limit: "1mb" }));

app.get("/api/health", (_req: Request, res: Response) => {
  res.json({
    ok: true,
    configured: hasApiKey(),
    defaultModel: getDefaultModel(),
    baseUrl: DEFAULT_BASE_URL,
  });
});

app.get("/api/config", (_req: Request, res: Response) => {
  const defaultModel = getDefaultModel();
  const models = Array.from(new Set([defaultModel, ...KNOWN_MODELS]));
  res.json({
    defaultModel,
    models,
    configured: hasApiKey(),
  });
});

app.post("/api/chat", async (req: Request, res: Response) => {
  if (!hasApiKey()) {
    res.status(500).json({ error: "XAI_API_KEY is not configured on the server." });
    return;
  }

  const body = req.body as ChatRequestBody;
  const messages = sanitizeMessages(body.messages);
  if (messages.length === 0) {
    res.status(400).json({ error: "messages must include at least one user turn." });
    return;
  }

  const model = (body.model ?? getDefaultModel()).trim() || getDefaultModel();
  const system = (body.system ?? "You are Grok, a helpful assistant.").trim();
  const payload: ChatMessage[] = [{ role: "system", content: system }, ...messages];

  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders?.();

  const client = new OpenAI({
    apiKey: getApiKey(),
    baseURL: DEFAULT_BASE_URL,
  });

  try {
    const stream = await client.chat.completions.create({
      model,
      messages: payload,
      stream: true,
    });

    for await (const chunk of stream) {
      const token = chunk.choices[0]?.delta?.content;
      if (token) {
        writeEvent(res, { type: "token", content: token });
      }
    }
    writeEvent(res, { type: "done" });
    res.end();
  } catch (error) {
    const message = error instanceof Error ? error.message : "Upstream request failed.";
    writeEvent(res, { type: "error", message });
    res.end();
  }
});

if (existsSync(distDir)) {
  app.use(express.static(distDir));
  app.get(/.*/, (req: Request, res: Response) => {
    if (req.path.startsWith("/api/")) {
      res.status(404).json({ error: "Not found" });
      return;
    }
    const indexPath = join(distDir, "index.html");
    if (!existsSync(indexPath)) {
      res.status(404).send("UI build not found. Run npm run build.");
      return;
    }
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    createReadStream(indexPath).pipe(res);
  });
}

const port = getPort();
app.listen(port, () => {
  console.log(`grok-web-chat listening on http://localhost:${port}`);
});

function sanitizeMessages(messages: ChatMessage[] | undefined): ChatMessage[] {
  if (!Array.isArray(messages)) {
    return [];
  }
  return messages
    .filter((item) => item && (item.role === "user" || item.role === "assistant"))
    .map((item) => ({
      role: item.role,
      content: String(item.content ?? "").slice(0, 32_000),
    }))
    .filter((item) => item.content.trim().length > 0);
}

function writeEvent(res: Response, payload: Record<string, string>): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}
