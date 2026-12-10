// Noah's background jobs, as the distillation scripts see them: how to build
// each job's prompt (from backgroundPrompts.ts — the exact text Noah sends),
// how Noah reads the model's answer, and how to mark an answer against a
// known right answer.
import { describeVoice, memoryFactPrompt, settingsPrompt, searchFollowupPrompt, searchQueryPrompt, compareQuestionPrompt } from "../backgroundPrompts";

export const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/api/generate";

// Fixed context so results don't change from day to day. Matches Noah's
// real setup when this was written.
export const EVAL_TODAY = new Date("2026-12-09T12:00:00");
export const EVAL_FACTS = { birthday: "January 3rd, 2002", age: 24, cat_name: "Cheesestring", job_title: "Software Development Engineer in Test (SDET)" };
export const VOICES = ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa"];
const VOICE_LIST = VOICES.map(v => `${v} = ${describeVoice(v)}`).join("; ");

// Same words Noah uses to correct a relative speed request (server.ts).
const SPEED_FASTER_PATTERN = /\b(faster|quicker|more quickly|speed (it )?up)\b/i;
const SPEED_SLOWER_PATTERN = /\b(slower|more slowly|slow (it )?down)\b/i;
const QUERY_STOPWORDS = ["noah", "hey"];

export type JobName = "memory" | "memoryExplicit" | "settings" | "followup" | "searchQuery" | "compare";

// One test/training case. `gold` is the right answer, in the job's own
// format (see score()); absent for unlabelled training inputs.
export interface Case {
  job: JobName;
  message: string;
  topic?: string;        // followup only
  // Per-case situation (training data varies these; the test set uses the
  // fixed EVAL_* values).
  facts?: Record<string, unknown>;
  today?: string;        // ISO date
  state?: { voice: string; speed: number; cameraOn: boolean };
  gold?: any;
  note?: string;
}

export interface JobSpec {
  numPredict: number;    // Noah's own limit for this job
  temperature: number;   // Noah's own temperature for this job
  prompt(c: Case): string;
}

export const JOBS: Record<JobName, JobSpec> = {
  memory: { numPredict: 150, temperature: 0, prompt: c => memoryFactPrompt({ message: c.message, explicit: false, facts: c.facts ?? EVAL_FACTS, today: c.today ? new Date(c.today) : EVAL_TODAY }) },
  memoryExplicit: { numPredict: 150, temperature: 0, prompt: c => memoryFactPrompt({ message: c.message, explicit: true, facts: c.facts ?? EVAL_FACTS, today: c.today ? new Date(c.today) : EVAL_TODAY }) },
  settings: { numPredict: 200, temperature: 0, prompt: c => settingsPrompt({ message: c.message, voiceList: VOICE_LIST, currentVoice: c.state?.voice ?? "am_michael,am_adam", currentSpeed: c.state?.speed ?? 1, cameraOn: c.state?.cameraOn ?? false }) },
  followup: { numPredict: 5, temperature: 0, prompt: c => searchFollowupPrompt({ topic: c.topic!, message: c.message }) },
  searchQuery: { numPredict: 30, temperature: 0.3, prompt: c => searchQueryPrompt(c.message) },
  compare: { numPredict: 40, temperature: 0.3, prompt: c => compareQuestionPrompt(c.message) },
};

export interface ModelCall {
  text: string;          // the answer (thinking stripped)
  ms: number;
  tokens: number;
}

// think: let a teacher reason before answering. Only its final answer is
// kept, so the student still learns to answer directly. Needs a much larger
// token budget, since thinking counts towards num_predict.
export async function runModel(model: string, prompt: string, numPredict: number, temperature: number, think = false, timeoutMs = 300000): Promise<ModelCall> {
  const started = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(OLLAMA_URL, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, prompt, stream: false, think, options: { num_predict: think ? Math.max(numPredict, 4096) : numPredict, num_ctx: 16384, temperature } }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} ${await res.text().catch(() => "")}`.trim());
    const data = await res.json() as { response: string; eval_count?: number };
    return { text: data.response, ms: Date.now() - started, tokens: data.eval_count ?? 0 };
  } finally {
    clearTimeout(timer);
  }
}

function parseJson(raw: string): any {
  try { return JSON.parse(raw.match(/\{[\s\S]*\}/)?.[0] ?? "null"); } catch { return null; }
}
const lower = (x: unknown) => String(x ?? "").toLowerCase();
const anyIn = (text: string, alts: string[]) => alts.some(a => text.includes(a.toLowerCase()));

// Reads a model's raw answer the way Noah does, into a comparable form.
export function interpret(c: Case, raw: string): any {
  switch (c.job) {
    case "memory":
    case "memoryExplicit": {
      const p = parseJson(raw);
      if (!p || typeof p !== "object") return { invalid: true };
      if (p.remember !== true) return false;
      return { key: lower(p.key), value: String(p.value ?? ""), phrase: String(p.phrase ?? "") };
    }
    case "settings": {
      const p = parseJson(raw);
      if (!p || typeof p !== "object") return { invalid: true };
      if (p.settings !== true || !p.changes || typeof p.changes !== "object") return false;
      const ch = { ...p.changes };
      // Noah's own correction: no number in the message = relative request.
      if (ch.speed !== undefined && ch.speed !== "default" && !/\d/.test(c.message)) {
        if (SPEED_FASTER_PATTERN.test(c.message)) ch.speed = "faster";
        else if (SPEED_SLOWER_PATTERN.test(c.message)) ch.speed = "slower";
      }
      return ch;
    }
    case "followup":
      return /FOLLOWUP/i.test(raw) && !/\bNEW\b/i.test(raw) ? "FOLLOWUP" : "NEW";
    case "searchQuery":
      return raw.replace(/["'\n]+/g, " ").trim();
    case "compare":
      return raw.trim().replace(/^["']|["']$/g, "");
  }
}

// Gold formats:
//  memory / memoryExplicit: false, or { value: ["any", "of", "these"] } — the
//    saved value must contain one of them (case-insensitive).
//  settings: false, or { setting: expected } where expected is a value or an
//    array of acceptable values; mic/speaker match if either contains the
//    other. Every expected setting must match and no others may be set.
//  followup: "FOLLOWUP" | "NEW".
//  searchQuery / compare: { must: [["alt", "alt"], ...], mustNot?: [...] }
//    — each group needs one of its words; none of mustNot may appear.
export function score(c: Case, got: any): { ok: boolean; why?: string } {
  const gold = c.gold;
  switch (c.job) {
    case "memory":
    case "memoryExplicit": {
      if (got?.invalid) return { ok: false, why: "no valid JSON" };
      if (gold === false) return got === false ? { ok: true } : { ok: false, why: `offered to remember ${got.key}=${got.value}` };
      if (got === false) return { ok: false, why: "missed it" };
      return anyIn(lower(got.value), gold.value) ? { ok: true } : { ok: false, why: `wrong value "${got.value}"` };
    }
    case "settings": {
      if (got?.invalid) return { ok: false, why: "no valid JSON" };
      if (gold === false) return got === false ? { ok: true } : { ok: false, why: `changed ${JSON.stringify(got)}` };
      if (got === false) return { ok: false, why: "not treated as a settings request" };
      for (const [k, want] of Object.entries(gold)) {
        const wants = Array.isArray(want) ? want : [want];
        const have = got[k];
        const match = (k === "mic" || k === "speaker")
          ? wants.some(w => typeof have === "string" && (lower(have).includes(lower(w)) || lower(w).includes(lower(have))) && (w === "default") === (lower(have) === "default"))
          : wants.some(w => w === have);
        if (!match) return { ok: false, why: `${k}: wanted ${JSON.stringify(want)}, got ${JSON.stringify(have)}` };
      }
      const extra = Object.keys(got).filter(k => !(k in gold) && got[k] !== null && got[k] !== undefined);
      return extra.length ? { ok: false, why: `also changed ${extra.join(", ")}` } : { ok: true };
    }
    case "followup":
      return got === gold ? { ok: true } : { ok: false, why: `said ${got}` };
    case "searchQuery":
    case "compare": {
      const text = lower(got);
      const words = text.split(/\s+/).filter(Boolean).length;
      if (!text) return { ok: false, why: "empty" };
      if (c.job === "searchQuery" && (words < 2 || words > 10)) return { ok: false, why: `${words} words: "${got}"` };
      const missing = gold.must.find((g: string[]) => !anyIn(text, g));
      if (missing) return { ok: false, why: `missing ${missing[0]}: "${got}"` };
      const banned = [...(gold.mustNot ?? []), ...(c.job === "searchQuery" ? QUERY_STOPWORDS : [])].find((w: string) => new RegExp(`\\b${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(text));
      return banned ? { ok: false, why: `contains "${banned}": "${got}"` } : { ok: true };
    }
  }
}
