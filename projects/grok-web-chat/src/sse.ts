export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface StreamHandlers {
  onToken: (token: string) => void;
  onDone: () => void;
  onError: (message: string) => void;
}

export async function streamChat(
  body: { model: string; system: string; messages: ChatTurn[] },
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { error?: string };
      if (payload.error) {
        message = payload.error;
      }
    } catch {
      // Keep the status-based message.
    }
    handlers.onError(message);
    return;
  }

  if (!response.body) {
    handlers.onError("The server returned an empty stream.");
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part
        .split("\n")
        .map((entry) => entry.trim())
        .find((entry) => entry.startsWith("data:"));
      if (!line) {
        continue;
      }
      const raw = line.slice(5).trim();
      if (!raw) {
        continue;
      }
      const event = JSON.parse(raw) as { type: string; content?: string; message?: string };
      if (event.type === "token" && event.content) {
        handlers.onToken(event.content);
      } else if (event.type === "error") {
        handlers.onError(event.message ?? "Stream error");
        return;
      } else if (event.type === "done") {
        handlers.onDone();
        return;
      }
    }
  }

  handlers.onDone();
}
