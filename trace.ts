// "What I did": a record, per chat request, of what Noah actually did to answer: which model calls
// he made and how long each took, which web or local services he reached, and (for long jobs) the
// phases. The page shows it as a small collapsible card under the reply.
//
// It is built without touching the many places that do the work: every request runs inside an
// AsyncLocalStorage, and a wrapper around fetch notes each call made while that request is running.
// A leaf module (imports nothing of Noah's), so anything can use it without an import loop.
//
// The same fetch wrapper keeps a log of which OUTSIDE hosts the server has contacted since it started
// (host name and a count only, never paths or queries), which is what the private-mode audit reports.

import { AsyncLocalStorage } from "async_hooks";

export type StepKind = "model" | "web" | "local" | "tool" | "phase";
export interface TraceStep { kind: StepKind; label: string; detail?: string; ms: number }
export interface Trace {
  startedAt: number;
  intent: string | null;
  steps: TraceStep[];
  purpose: string | null;                       // what the next model call is for, if the caller said
  phase: { label: string; since: number } | null;
}

export const MAX_STEPS = 40;
const store = new AsyncLocalStorage<Trace>();

export function newTrace(now: number = Date.now()): Trace {
  return { startedAt: now, intent: null, steps: [], purpose: null, phase: null };
}

// Express middleware: everything the request does afterwards (including after awaits) sees its own trace.
export function traceMiddleware(_req: unknown, _res: unknown, next: () => void): void {
  store.run(newTrace(), next);
}

export function currentTrace(): Trace | undefined {
  return store.getStore();
}

export function addStep(trace: Trace, step: TraceStep): void {
  if (trace.steps.length >= MAX_STEPS) return;
  const last = trace.steps[trace.steps.length - 1];
  // The same thing straight after itself is one line ("web search x3"), not three.
  const baseDetail = (d?: string) => (d ?? "").replace(/(^| )x\d+$/, "");
  if (last && last.kind === step.kind && last.label === step.label && baseDetail(last.detail) === baseDetail(step.detail) && step.kind !== "phase") {
    last.ms += step.ms;
    const n = Number(/(?:^| )x(\d+)$/.exec(last.detail ?? "")?.[1] ?? 1);
    last.detail = `${baseDetail(last.detail)} x${n + 1}`.trim();
    return;
  }
  trace.steps.push(step);
}

export function setTraceIntent(intent: string | null): void {
  const t = store.getStore();
  if (t) t.intent = intent;
}

// Says what the model calls made inside `work` are for ("deciding what you meant").
export async function withPurpose<T>(purpose: string, work: () => Promise<T>): Promise<T> {
  const t = store.getStore();
  if (!t) return work();
  const before = t.purpose;
  t.purpose = purpose;
  try { return await work(); } finally { t.purpose = before; }
}

// A model call that doesn't go through fetch's non-streaming path (the streamed answer) notes itself.
export function noteModelCall(model: string, ms: number, images = false, purpose?: string): void {
  const t = store.getStore();
  if (t) addStep(t, modelStep(t, model, ms, images, purpose));
}

function modelStep(t: Trace, model: string, ms: number, images: boolean, purpose?: string): TraceStep {
  return { kind: "model", label: purpose ?? t.purpose ?? "asking the model", detail: images ? `${model} (looking at a picture)` : model, ms };
}

// A long job (3D model, picture, report) moves through phases: each lasts until the next begins.
export function tracePhase(label: string): void {
  const t = store.getStore();
  if (!t) return;
  closePhase(t, Date.now());
  t.phase = { label, since: Date.now() };
}

function closePhase(t: Trace, now: number): void {
  if (t.phase) addStep(t, { kind: "phase", label: t.phase.label, ms: now - t.phase.since });
  t.phase = null;
}

// ---------------------------------------------------------------------------------------------
// What the page is told.

const INTENT_WORDS: Record<string, string> = {
  CAMERA: "a question about what the camera sees",
  FACES: "something about faces Noah knows",
  VOICES: "something about voices Noah knows",
  WEATHER: "a weather question",
  NEWS: "a request for the news",
  SEARCH: "something to look up on the web",
  RESEARCH: "a research report",
  SONG: "\"what song is this?\"",
  RECALL: "a question about an earlier conversation",
  STATUS: "a question about how Noah's services are doing",
  HARDWARE: "a question about this PC's hardware",
  MODELS: "a question about which AI models fit",
  IMAGE: "a picture to make or edit",
  "3D": "a 3D model to make or edit",
  SETTINGS: "a settings change",
  MEMORY: "something for Noah to remember",
  CORRECTION: "a correction",
  BIG: "something needing care or a tool",
  CHAT: "ordinary conversation",
  EMAIL: "an email request (from your own words)",
};

export interface TraceSummary { totalMs: number; understood: string; steps: TraceStep[] }

export function summarize(t: Trace, now: number = Date.now()): TraceSummary {
  const copy: Trace = { ...t, steps: t.steps.map(s => ({ ...s })) };
  closePhase(copy, now);
  const understood = copy.intent
    ? INTENT_WORDS[copy.intent] ?? copy.intent.toLowerCase()
    : "worked out from keywords (the model's label wasn't available)";
  return { totalMs: Math.max(0, now - t.startedAt), understood, steps: copy.steps };
}

export function traceFields(t: Trace | undefined, now?: number): { trace?: TraceSummary } {
  return t ? { trace: summarize(t, now) } : {};
}

// ---------------------------------------------------------------------------------------------
// The fetch wrapper: notes each call into the running request's trace, and keeps the outside-host log.

const LOCAL_NAMES: Record<string, string> = {
  "8888": "web search (local SearXNG)",
  "5001": "speech service",
  "5002": "camera and face service",
  "9000": "Fusion 360 bridge",
};

export function isLoopbackHost(host: string): boolean {
  const h = host.toLowerCase().replace(/^\[|\]$/g, "");
  return h === "localhost" || h === "::1" || h === "0.0.0.0" || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(h) || h.endsWith(".localhost");
}

export interface HostUse { host: string; count: number; firstAt: number; lastAt: number }
const outsideHosts = new Map<string, HostUse>();

export function noteOutsideHost(host: string, now: number = Date.now()): void {
  const h = host.toLowerCase();
  const seen = outsideHosts.get(h);
  if (seen) { seen.count++; seen.lastAt = now; }
  else outsideHosts.set(h, { host: h, count: 1, firstAt: now, lastAt: now });
}

export function outsideHostLog(): HostUse[] {
  return [...outsideHosts.values()].sort((a, b) => b.lastAt - a.lastAt);
}

export function resetOutsideHostLog(): void {
  outsideHosts.clear();
}

// Which step (if any) a finished fetch makes. Exported so it can be tested without a network.
export function stepForFetch(t: Trace, url: URL, body: unknown, ms: number): TraceStep | null {
  if (isLoopbackHost(url.hostname)) {
    if (url.port === "11434") {
      let model = "", images = false, streamed = false;
      try {
        const parsed = JSON.parse(typeof body === "string" ? body : "{}") as { model?: string; images?: unknown[]; stream?: boolean };
        model = parsed.model ?? "";
        images = Array.isArray(parsed.images) && parsed.images.length > 0;
        streamed = parsed.stream === true;
      } catch { /* not JSON: still a model call, just unnamed */ }
      if (streamed) return null;                 // a streamed answer notes itself when it finishes (noteModelCall)
      return modelStep(t, model || "a model", ms, images);
    }
    const name = LOCAL_NAMES[url.port];
    return name ? { kind: "local", label: name, ms } : null;
  }
  return { kind: "web", label: url.hostname, ms };
}

export function installFetchRecorder(): void {
  const g = globalThis as { fetch: typeof fetch; __noahFetchRecorder?: boolean };
  if (g.__noahFetchRecorder) return;
  g.__noahFetchRecorder = true;
  const real = g.fetch.bind(globalThis);
  g.fetch = (async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
    let url: URL | null = null;
    try { url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : (input as Request).url); } catch { /* relative or odd: not recorded */ }
    if (url && !isLoopbackHost(url.hostname)) noteOutsideHost(url.hostname);
    const trace = store.getStore();
    const started = Date.now();
    try {
      return await real(input, init);
    } finally {
      if (trace && url) {
        const step = stepForFetch(trace, url, init?.body, Date.now() - started);
        if (step) addStep(trace, step);
      }
    }
  }) as typeof fetch;
}
