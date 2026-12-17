// Standalone Ollama call usable outside the /api/chat request cycle — the
// cascade's own callOllama() (nested inside that handler) captures a
// request-scoped AbortController/selectedModel, so it can't be called from
// an independent REST route or a peer module. Split into its own leaf file
// (not left in server.ts) so agent.ts can use it too without creating a
// circular import: server.ts needs to import agent.ts's exports for its
// /api/agent/* routes, so agent.ts importing this back from server.ts would
// deadlock CommonJS's module-loading order (server.ts's top-of-file
// `require('./agent')` would run before server.ts's own definition of this
// function executed, so agent.ts would see it as undefined). A shared leaf
// both sides import from avoids that, same reasoning as search.ts.

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/api/generate";

// Noah's own chat/code models stay loaded for 30 min after each use instead
// of Ollama's default 5: reloading one costs ~7-9s (measured), which landed
// on the first message after every short break. Other models (benchmarks,
// comparisons) keep the default so they don't sit in VRAM. server.ts
// registers its models via setResidentModels.
const residentModels = new Set<string>();
export const RESIDENT_KEEP_ALIVE = process.env.NOAH_KEEP_ALIVE ?? "30m";
export function setResidentModels(models: string[]): void {
  residentModels.clear();
  for (const m of models) residentModels.add(m);
}
export function keepAliveFor(model: string): { keep_alive?: string } {
  return residentModels.has(model) ? { keep_alive: RESIDENT_KEEP_ALIVE } : {};
}

// `images` (raw base64, no data: prefix) is for the vision models.
export async function callOllamaModel(prompt: string, numPredict: number, model: string, timeoutMs = 60000, temperature = 0.3, images?: string[]): Promise<string> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(OLLAMA_URL, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        prompt,
        ...(images && images.length > 0 ? { images } : {}),
        stream: false,
        // Without this, some models (confirmed live: qwen3.5:4b) default to
        // "thinking" mode and put their real answer in a separate
        // `thinking` field, leaving `response` empty until num_predict runs
        // out mid-thought — matching the nested callOllama() in /api/chat,
        // which passes this explicitly for the same reason.
        think: false,
        ...keepAliveFor(model),
        options: { num_predict: numPredict, num_ctx: 16384, temperature }
      })
    });
    if (!res.ok) throw new Error(`Ollama connection failed: HTTP ${res.status} ${await res.text().catch(() => "")}`.trim());
    const data = await res.json() as { response: string };
    return data.response;
  } finally {
    clearTimeout(timeout);
  }
}
