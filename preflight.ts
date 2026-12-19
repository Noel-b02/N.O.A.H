// Preflight: a checklist for the real, running Noah. Each check only looks (GET requests and file
// reads, never a chat message), so it is safe to run against the Noah you're using.
//
//  - `npm run preflight` prints the list (scripts/preflight.ts asks the running server for it).
//  - A few seconds after Noah starts he runs it himself, writes the result to logs/preflight.log,
//    and, if something is wrong, says so once in the chat.
//
// Standalone like research.ts: server.ts supplies the settings and scripts/preflightcheck.ts supplies
// a pretend probe, so the checks and the wording can be tested offline.

import * as fs from "fs";
import * as path from "path";

export type Status = "pass" | "warn" | "fail" | "skip";

export interface Check {
  id: string;
  name: string;
  status: Status;
  detail: string;     // for the list and the log
  problem?: string;   // for the chat: "web search isn't responding"
  effect?: string;    // "I can't look things up right now"
  hint?: string;      // "Docker may not be running."
}

export interface Probe {
  // null means no answer at all (nothing listening, or too slow)
  get(url: string, timeoutMs?: number): Promise<{ status: number; text: string } | null>;
  readText(file: string): string | null;
  writable(dir: string): boolean;
}

export interface PreflightConfig {
  baseUrl: string;        // this Noah, e.g. http://127.0.0.1:3000
  ollamaBase: string;     // http://localhost:11434
  searxngUrl: string;
  speechUrl: string;
  visionUrl: string;
  speechExpected: boolean;  // false when it was switched off on purpose
  visionExpected: boolean;
  chatModel: string;
  codeModel: string;
  publicDir: string;
  dataDirs: string[];       // folders Noah has to be able to write to
  historyFile: string;
}

export const defaultProbe: Probe = {
  async get(url, timeoutMs = 3000) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs), redirect: "manual" });
      return { status: res.status, text: (await res.text()).slice(0, 400_000) };
    } catch { return null; }
  },
  readText(file) { try { return fs.readFileSync(file, "utf8"); } catch { return null; } },
  writable(dir) { try { fs.accessSync(dir, fs.constants.W_OK); return true; } catch { return false; } },
};

const pass = (id: string, name: string, detail: string): Check => ({ id, name, status: "pass", detail });
const skip = (id: string, name: string, detail: string): Check => ({ id, name, status: "skip", detail });
const lf = (s: string) => s.replace(/\r\n/g, "\n");
const hasModel = (names: string[], model: string) => names.some(n => n === model || n === `${model}:latest` || (!model.includes(":") && n.startsWith(`${model}:`)));
const names = (text: string, key: string): string[] | null => {
  try { return (JSON.parse(text)[key] as { name: string }[]).map(m => m.name); } catch { return null; }
};

// Files that must never be readable through the web page. A catch-all that answers every address with
// the page itself is not a leak, so an HTML answer doesn't count.
export const PRIVATE_PATHS = ["/.env", "/settings.json", "/server.ts", "/package.json", "/personality.txt", "/mcp-servers.json", "/memories/history/active.json", "/memories/memory.json", "/logs/noah.log"];
const looksLikePage = (text: string) => /^\s*<(!doctype|html)/i.test(text);

async function checkServer(c: PreflightConfig, p: Probe): Promise<Check[]> {
  const out: Check[] = [];
  const up = await p.get(`${c.baseUrl}/api/job-status`);
  if (!up || up.status !== 200) {
    out.push({ id: "server", name: "Noah's server", status: "fail", detail: `no answer from ${c.baseUrl}`, problem: "Noah's server isn't answering", effect: "nothing works", hint: "Start Noah, or check the terminal window for an error." });
    return out;
  }
  out.push(pass("server", "Noah's server", "answering"));

  const page = await p.get(`${c.baseUrl}/`);
  const disk = p.readText(path.join(c.publicDir, "index.html"));
  if (!page || page.status !== 200) out.push({ id: "page", name: "Chat page", status: "fail", detail: `the page returned ${page?.status ?? "nothing"}`, problem: "the chat page isn't being served", effect: "you can't use Noah in the browser", hint: "Check that public/index.html exists." });
  else if (disk === null) out.push(skip("page", "Chat page", "public/index.html not found on disk"));
  else if (lf(page.text) !== lf(disk)) out.push({ id: "page", name: "Chat page", status: "warn", detail: "the page being served differs from public/index.html", problem: "the chat page being served isn't the one on disk", effect: "you may be looking at an old copy of the page", hint: "Refresh the page, or restart Noah." });
  else out.push(pass("page", "Chat page", "served, and matches the file on disk"));

  const leaks: string[] = [];
  for (const file of PRIVATE_PATHS) {
    const r = await p.get(`${c.baseUrl}${file}`);
    if (r && r.status === 200 && !looksLikePage(r.text)) leaks.push(file);
  }
  out.push(leaks.length === 0
    ? pass("private", "Private files", `${PRIVATE_PATHS.length} checked, none can be read from the browser`)
    : { id: "private", name: "Private files", status: "fail", detail: `readable from the browser: ${leaks.join(", ")}`, problem: `private files can be read from the browser (${leaks.join(", ")})`, effect: "anything that reaches Noah's address could read them", hint: "Only the public folder should be served." });
  return out;
}

async function checkOllama(c: PreflightConfig, p: Probe): Promise<Check[]> {
  const version = await p.get(`${c.ollamaBase}/api/version`);
  if (!version || version.status !== 200) {
    const why = { problem: "Ollama isn't running", effect: "I can't think or answer", hint: "Start Ollama." };
    return [
      { id: "ollama", name: "Ollama", status: "fail", detail: `no answer from ${c.ollamaBase}`, ...why },
      skip("models", "Models installed", "needs Ollama"),
      skip("loaded", "Chat model loaded", "needs Ollama"),
    ];
  }
  const out: Check[] = [pass("ollama", "Ollama", "answering")];

  const tags = await p.get(`${c.ollamaBase}/api/tags`);
  const installed = tags ? names(tags.text, "models") : null;
  if (!installed) out.push({ id: "models", name: "Models installed", status: "warn", detail: "couldn't read Ollama's model list", problem: "I couldn't check which models are installed", effect: "a missing model would only show up when I need it" });
  else if (!hasModel(installed, c.chatModel)) out.push({ id: "models", name: "Models installed", status: "fail", detail: `${c.chatModel} isn't installed`, problem: `my chat model ${c.chatModel} isn't installed`, effect: "I can't chat", hint: 'Check "ollama list".' });
  else if (!hasModel(installed, c.codeModel)) out.push({ id: "models", name: "Models installed", status: "warn", detail: `${c.codeModel} isn't installed`, problem: `${c.codeModel} isn't installed`, effect: "harder questions, code, pictures I look at and research reports won't work", hint: `Run "ollama pull ${c.codeModel}".` });
  else out.push(pass("models", "Models installed", `${c.chatModel} and ${c.codeModel}`));

  const ps = await p.get(`${c.ollamaBase}/api/ps`);
  const loaded = ps ? names(ps.text, "models") : null;
  if (!loaded) out.push(skip("loaded", "Chat model loaded", "couldn't read what's loaded"));
  else if (!hasModel(loaded, c.chatModel)) out.push({ id: "loaded", name: "Chat model loaded", status: "warn", detail: `${c.chatModel} isn't loaded in memory`, problem: `${c.chatModel} isn't loaded yet`, effect: "my first reply will be slow (several seconds)" });
  else out.push(pass("loaded", "Chat model loaded", `${c.chatModel} is ready`));
  return out;
}

async function checkSearch(c: PreflightConfig, p: Probe): Promise<Check> {
  const r = await p.get(`${c.searxngUrl}/healthz`);
  return r && r.status === 200
    ? pass("search", "Web search", "answering")
    : { id: "search", name: "Web search", status: "fail", detail: `no answer from ${c.searxngUrl}`, problem: "web search isn't responding", effect: "I can't look things up or write research reports", hint: "The search container may not be running (is Docker open?)." };
}

async function checkSpeech(c: PreflightConfig, p: Probe): Promise<Check> {
  const r = await p.get(`${c.speechUrl}/health`);
  if (r && r.status === 200) return pass("speech", "Speech", "answering");
  if (!c.speechExpected) return skip("speech", "Speech", "switched off");
  return { id: "speech", name: "Speech", status: "fail", detail: `no answer from ${c.speechUrl}`, problem: "the speech service isn't running", effect: "there's no voice in or out", hint: "It may still be starting, or it failed to start (see logs/noah.log)." };
}

async function checkVision(c: PreflightConfig, p: Probe): Promise<Check> {
  const r = await p.get(`${c.visionUrl}/health`);
  if (r && r.status === 200) return pass("vision", "Camera", "answering");
  if (!c.visionExpected) return skip("vision", "Camera", "switched off");
  return { id: "vision", name: "Camera", status: "fail", detail: `no answer from ${c.visionUrl}`, problem: "the camera service isn't running", effect: "I can't see or recognise anyone", hint: "Another app may be using the camera, or it failed to start." };
}

function checkFiles(c: PreflightConfig, p: Probe): Check[] {
  const out: Check[] = [];
  const blocked = c.dataDirs.filter(d => !p.writable(d));
  out.push(blocked.length === 0
    ? pass("writable", "Saving data", "conversations and logs can be written")
    : { id: "writable", name: "Saving data", status: "fail", detail: `can't write to: ${blocked.join(", ")}`, problem: "I can't save to my data folders", effect: "conversations and logs won't be kept", hint: "Check the folder's permissions and the disk space." });
  const history = p.readText(c.historyFile);
  if (history === null) out.push(pass("history", "Conversation file", "none yet"));
  else {
    try { JSON.parse(history); out.push(pass("history", "Conversation file", "readable")); }
    catch { out.push({ id: "history", name: "Conversation file", status: "warn", detail: `${c.historyFile} isn't valid JSON`, problem: "my current conversation file is damaged", effect: "this conversation may not load properly", hint: "There's a backup beside it." }); }
  }
  return out;
}

export async function runPreflight(c: PreflightConfig, p: Probe = defaultProbe): Promise<Check[]> {
  const [server, ollama, search, speech, vision] = await Promise.all([checkServer(c, p), checkOllama(c, p), checkSearch(c, p), checkSpeech(c, p), checkVision(c, p)]);
  return [...server, ...ollama, search, speech, vision, ...checkFiles(c, p)];
}

export const problemsOf = (results: Check[]) => results.filter(r => r.status === "fail" || r.status === "warn").sort((a, b) => Number(b.status === "fail") - Number(a.status === "fail"));

export function summaryLine(results: Check[]): string {
  const n = (s: Status) => results.filter(r => r.status === s).length;
  return `${n("pass")} passed, ${n("fail")} failed, ${n("warn")} warning${n("warn") === 1 ? "" : "s"}${n("skip") ? `, ${n("skip")} skipped` : ""}`;
}

// The speech service needs about a minute after Noah starts to load its models, so a startup check
// that finds it missing is usually early, not broken. Check once more before saying anything.
export const SPEECH_RECHECK_MS = 60_000;
export const speechStillLoading = (results: Check[]) => results.some(r => r.id === "speech" && r.status === "fail");

export async function startupResults(run: (source: string) => Promise<Check[]>, wait: (ms: number) => Promise<void>, recheckMs: number = SPEECH_RECHECK_MS): Promise<Check[]> {
  const first = await run("startup");
  if (!speechStillLoading(first)) return first;
  await wait(recheckMs);
  return run("startup recheck");
}

const sentence = (s: string) => s.replace(/[.!?]+$/, "");

// The one message Noah shows after starting: null when there's nothing to say.
export function startupNotice(results: Check[]): string | null {
  const bad = problemsOf(results);
  if (bad.length === 0) return null;
  if (bad.length === 1) {
    const b = bad[0];
    return `Startup check: ${b.problem ?? b.detail}${b.effect ? `, so ${sentence(b.effect)}` : ""}.${b.hint ? ` ${b.hint}` : ""}`;
  }
  const list = bad.map(b => `${b.problem ?? b.detail}${b.effect ? ` (${sentence(b.effect)})` : ""}`).join("; ");
  return `Startup check found ${bad.length} problems: ${list}. Details are in logs/preflight.log.`;
}

// For the terminal: one line per check.
export function formatList(results: Check[]): string {
  const mark: Record<Status, string> = { pass: "✔", fail: "✘", warn: "!", skip: "-" };
  return [...results.map(r => `${mark[r.status]} ${r.name.padEnd(20)} ${r.detail}`), "", summaryLine(results)].join("\n");
}

// For logs/preflight.log: a header line, then one line per problem (so a clean run is one line).
export function logText(results: Check[], when: Date, source: string): string {
  const head = `${when.toISOString()} [${source}] ${summaryLine(results)}`;
  const lines = problemsOf(results).map(b => `  ${b.status.toUpperCase()} ${b.name}: ${b.detail}${b.effect ? ` -> ${b.effect}` : ""}`);
  return [head, ...lines].join("\n") + "\n";
}

const LOG_LIMIT = 200_000;
export function appendLog(file: string, text: string): void {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    try { if (fs.statSync(file).size > LOG_LIMIT) fs.renameSync(file, file + ".old"); } catch { /* no log yet */ }
    fs.appendFileSync(file, text);
  } catch (err: any) {
    console.warn("[preflight] couldn't write the log:", err.message);
  }
}
