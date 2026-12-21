// The globe: God's Eye View (github.com/bilawalsidhu/gods-eye-view, MIT) is a separate program that Noah
// starts on request and shows inside his own window, in a frame. Noah never copies its code into his page:
// it fetches live data (flights, ships, satellites, map imagery) from many outside providers by itself,
// which Noah's own page promises not to do, so it stays another site's page.
//
// It refuses to be framed unless told otherwise, so Noah runs its server through globe-serve.mjs, which lets
// Noah's own address (and no other) frame the main page. None of its files are changed.
//
// This file only knows where it is installed, whether it is running, and how to start and stop it. It is
// given the things it touches (spawn, fetch, the file system) so scripts/globecheck.ts can test it offline.

import * as fs from "fs";
import * as path from "path";
import { ChildProcess, execFileSync, spawn } from "child_process";

export const GLOBE_PORT = Number(process.env.GLOBE_PORT) || 4173;
export const GLOBE_URL = `http://localhost:${GLOBE_PORT}/`;
const SERVE_SCRIPT = path.join(__dirname, "globe-serve.mjs");

// The only pages allowed to frame the globe: Noah's own, by either spelling of this PC.
export function frameAncestors(noahPort: number): string {
  return `http://localhost:${noahPort} http://127.0.0.1:${noahPort}`;
}
const START_TIMEOUT_MS = 90_000;

// Where it is installed: GLOBE_DIR, or a folder called gods-eye-view next to Noah's own.
export function globeDir(env: NodeJS.ProcessEnv, root: string): string {
  return env.GLOBE_DIR ? path.resolve(env.GLOBE_DIR) : path.join(path.dirname(root), "gods-eye-view");
}

export interface Installed { ok: boolean; why?: string; vite?: string }

export function checkInstalled(dir: string, exists: (p: string) => boolean = fs.existsSync, read: (p: string) => string = p => fs.readFileSync(p, "utf8")): Installed {
  const pkg = path.join(dir, "package.json");
  if (!exists(pkg)) return { ok: false, why: `it isn't installed (no ${dir})` };
  try {
    if (JSON.parse(read(pkg)).name !== "gods-eye-view") return { ok: false, why: `${dir} isn't God's Eye View` };
  } catch { return { ok: false, why: `${dir}\\package.json can't be read` }; }
  const vite = path.join(dir, "node_modules", "vite", "bin", "vite.js");
  if (!exists(vite)) return { ok: false, why: "its packages aren't installed (run npm ci --ignore-scripts in its folder)" };
  return { ok: true, vite };
}

// Only these variables reach it: it is someone else's code, so it doesn't get Noah's keys and tokens.
const PASS_THROUGH = ["PATH", "Path", "SystemRoot", "SYSTEMROOT", "windir", "TEMP", "TMP", "USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA", "ProgramData", "ProgramFiles", "ComSpec", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"];
export function globeEnv(env: NodeJS.ProcessEnv, ancestors: string): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const key of PASS_THROUGH) if (env[key] !== undefined) out[key] = env[key];
  out.HOST = "localhost";             // the app only listens on this PC
  out.PORT = String(GLOBE_PORT);
  out.NOAH_FRAME_ANCESTORS = ancestors;
  out.PUPPETEER_SKIP_DOWNLOAD = "1";
  return out;
}

// ---- the globe's own API keys ----
// Its keys live in a .env inside ITS folder, which it reads itself. They are never in Noah's .env and never
// pass through Noah or his page: Noah only says which are filled in (names, never values) and opens the file
// for you to type them into.
export interface KeyInfo { name: string; unlocks: string; free?: string; set: boolean }

const KEYS: Omit<KeyInfo, "set">[] = [
  { name: "AISSTREAM_API_KEY", unlocks: "live ships (AIS)", free: "free key at aisstream.io" },
  { name: "OPENSKY_CLIENT_ID", unlocks: "more flight data (OpenSky, with the secret below)", free: "free account at opensky-network.org" },
  { name: "OPENSKY_CLIENT_SECRET", unlocks: "more flight data (OpenSky, with the id above)", free: "free account at opensky-network.org" },
  { name: "CESIUM_ION_TOKEN", unlocks: "3D terrain, imagery and Google 3D cities through Cesium", free: "free tier at ion.cesium.com" },
  { name: "GOOGLE_MAPS_API_KEY", unlocks: "Google 3D cities, place search, Street View (shows in the browser, restrict it in Google Cloud)" },
  { name: "MAPILLARY_CLIENT_TOKEN", unlocks: "street-level photos (shows in the browser)", free: "free at mapillary.com/developer" },
  { name: "LL2_API_TOKEN", unlocks: "rocket launch schedule without rate limits", free: "free at thespacedevs.com" },
  { name: "OPENAI_API_KEY", unlocks: "voice and chat inside the globe. It sends what you say to OpenAI, so Noah doesn't recommend it" },
  { name: "GEMINI_API_KEY", unlocks: "voice and chat inside the globe. It sends what you say to Google, so Noah doesn't recommend it" },
];

export function keysFile(dir: string): string { return path.join(dir, ".env"); }

// Names with a value on an uncommented line. Values are read only to see that they are not empty.
export function filledKeys(text: string): Set<string> {
  const out = new Set<string>();
  for (const line of text.split(/\r?\n/)) {
    const m = /^\s*([A-Z][A-Z0-9_]*)\s*=\s*(.*)$/.exec(line);
    if (!m) continue;
    const value = m[2].replace(/\s+#.*$/, "").trim().replace(/^["']|["']$/g, "");
    if (value) out.add(m[1]); else out.delete(m[1]);
  }
  return out;
}

export function keyStatus(dir: string, read: (p: string) => string = p => fs.readFileSync(p, "utf8"), exists: (p: string) => boolean = fs.existsSync): { file: string; exists: boolean; keys: KeyInfo[] } {
  const file = keysFile(dir);
  const filled = exists(file) ? filledKeys(read(file)) : new Set<string>();
  return { file, exists: exists(file), keys: KEYS.map(k => ({ ...k, set: filled.has(k.name) })) };
}

// Makes the keys file from the globe's own template (every key blank) if there isn't one, readable by you only.
export function ensureKeysFile(dir: string, exists: (p: string) => boolean = fs.existsSync, copy: (from: string, to: string) => void = fs.copyFileSync, lockDown: (file: string) => void = ownerOnly): { ok: boolean; file: string; created: boolean; error?: string } {
  const file = keysFile(dir);
  if (exists(file)) return { ok: true, file, created: false };
  const example = path.join(dir, ".env.example");
  if (!exists(example)) return { ok: false, file, created: false, error: "the globe has no .env.example to start from" };
  try { copy(example, file); lockDown(file); } catch (e) { return { ok: false, file, created: false, error: (e as Error).message }; }
  return { ok: true, file, created: true };
}

function ownerOnly(file: string): void {
  if (process.platform !== "win32" || !process.env.USERNAME) return;
  try { execFileSync("icacls", [file, "/inheritance:r", "/grant:r", `${process.env.USERNAME}:(R,W)`], { stdio: "ignore" }); } catch { /* the folder's own permissions still apply */ }
}

// Opens the file in Notepad for you to type into. The path is always the one worked out above, never from a request.
export function openKeysFile(file: string, spawnImpl: typeof spawn = spawn): void {
  const child = spawnImpl(process.platform === "win32" ? "notepad.exe" : "xdg-open", [file], { detached: true, stdio: "ignore" });
  child.on("error", () => {});
  child.unref();
}

export type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; text(): Promise<string>; headers?: { get(name: string): string | null } }>;

// Is God's Eye View itself answering on the port (and not something else)?
export async function globeRunning(fetchImpl: FetchLike = fetch as unknown as FetchLike, url = GLOBE_URL): Promise<boolean> {
  try {
    const res = await fetchImpl(url, { signal: AbortSignal.timeout(2000) });
    return res.ok && /God'?s Eye View/i.test(await res.text());
  } catch { return false; }
}

// Does the running globe let Noah's page frame it? (A globe started some other way won't.)
export async function globeEmbeddable(ancestors: string, fetchImpl: FetchLike = fetch as unknown as FetchLike): Promise<boolean> {
  try {
    const res = await fetchImpl(GLOBE_URL, { signal: AbortSignal.timeout(2000) });
    const csp = res.headers?.get("content-security-policy") ?? "";
    const first = ancestors.split(" ")[0];
    return res.ok && !res.headers?.get("x-frame-options") && new RegExp(`frame-ancestors[^;]*${first.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`).test(csp);
  } catch { return false; }
}

// A globe left running from an earlier start (e.g. Noah was killed) keeps the old settings. Stops it if, and
// only if, the program on the port is God's Eye View's own server from the given folder.
export function stopStrayGlobe(dir: string, port: number): boolean {
  if (process.platform !== "win32") return false;
  try {
    const out = execFileSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
      "$d=$env:NOAH_GLOBE_DIR; $n=0; Get-NetTCPConnection -LocalPort $env:NOAH_GLOBE_PORT -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { $p=Get-CimInstance Win32_Process -Filter ('ProcessId='+$_); if ($p -and $p.CommandLine -and $p.CommandLine.Contains($d) -and $p.CommandLine -match 'vite|globe-serve') { Stop-Process -Id $_ -Force; $n++ } }; $n"],
      { env: { ...process.env, NOAH_GLOBE_DIR: dir, NOAH_GLOBE_PORT: String(port) }, encoding: "utf8", timeout: 15000 });
    return Number(out.trim()) > 0;
  } catch { return false; }
}

export interface GlobeStatus { installed: boolean; running: boolean; starting: boolean; url: string; problem?: string }
export interface OpenResult { ok: boolean; url: string; started?: boolean; error?: string }

export interface GlobeDeps {
  dir: string;
  noahPort?: number;                      // the port Noah's own page is served on (the only page allowed to frame it)
  reclaim?: () => boolean;                // stops a globe left running with the wrong settings
  exists?: (p: string) => boolean;
  read?: (p: string) => string;
  fetchImpl?: FetchLike;
  spawnImpl?: typeof spawn;
  killTree?: (child: ChildProcess) => void;
  sleep?: (ms: number) => Promise<void>;
  now?: () => number;
  node?: string;
  log?: (line: string) => void;
}

export function createGlobe(deps: GlobeDeps) {
  const exists = deps.exists ?? fs.existsSync;
  const read = deps.read ?? ((p: string) => fs.readFileSync(p, "utf8"));
  const fetchImpl = deps.fetchImpl ?? (fetch as unknown as FetchLike);
  const spawnImpl = deps.spawnImpl ?? spawn;
  const sleep = deps.sleep ?? ((ms: number) => new Promise<void>(r => setTimeout(r, ms)));
  const now = deps.now ?? Date.now;
  const log = deps.log ?? (() => {});
  const ancestors = frameAncestors(deps.noahPort ?? 3000);
  const reclaim = deps.reclaim ?? (() => stopStrayGlobe(deps.dir, GLOBE_PORT));
  const killTree = deps.killTree ?? ((child: ChildProcess) => {
    if (!child.pid) return;
    if (process.platform === "win32") { try { execFileSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" }); } catch { /* already gone */ } }
    else child.kill();
  });
  let child: ChildProcess | null = null;
  let starting: Promise<OpenResult> | null = null;
  let lastOutput = "";

  async function status(): Promise<GlobeStatus> {
    const inst = checkInstalled(deps.dir, exists, read);
    return { installed: inst.ok, running: await globeRunning(fetchImpl), starting: starting !== null, url: GLOBE_URL, ...(inst.ok ? {} : { problem: inst.why }) };
  }

  async function startNow(): Promise<OpenResult> {
    const inst = checkInstalled(deps.dir, exists, read);
    if (!inst.ok) return { ok: false, url: GLOBE_URL, error: `The globe isn't ready: ${inst.why}.` };
    log(`[globe] starting God's Eye View from ${deps.dir} on port ${GLOBE_PORT}`);
    lastOutput = "";
    let died: string | null = null;
    // If something else already holds the port it says so, instead of quietly moving to another one.
    child = spawnImpl(deps.node ?? process.execPath, [SERVE_SCRIPT, deps.dir], {
      cwd: deps.dir, env: globeEnv(process.env, ancestors), stdio: ["ignore", "pipe", "pipe"], windowsHide: true,
    });
    const keep = (d: Buffer) => { lastOutput = (lastOutput + d.toString()).slice(-1500); };
    child.stdout?.on("data", keep);
    child.stderr?.on("data", keep);
    child.on("error", err => { died = err.message; });
    child.on("exit", (code, signal) => { died = `it stopped (code ${code}${signal ? `, ${signal}` : ""})`; child = null; log(`[globe] God's Eye View exited (code=${code}, signal=${signal})`); });

    const deadline = now() + START_TIMEOUT_MS;
    while (now() < deadline) {
      if (died) {
        const busy = /already in use|EADDRINUSE|port .* is in use/i.test(lastOutput);
        return { ok: false, url: GLOBE_URL, error: busy ? `Port ${GLOBE_PORT} is used by something else. Set GLOBE_PORT to another number.` : `The globe didn't start: ${died}.${lastOutput ? ` ${lastOutput.trim().split("\n").slice(-2).join(" ")}` : ""}` };
      }
      if (await globeRunning(fetchImpl)) return { ok: true, url: GLOBE_URL, started: true };
      await sleep(500);
    }
    stop();
    return { ok: false, url: GLOBE_URL, error: "The globe took too long to start." };
  }

  // Makes sure it is running and says where. Two clicks at once share one start.
  async function open(): Promise<OpenResult> {
    if (await globeRunning(fetchImpl)) {
      if (await globeEmbeddable(ancestors, fetchImpl)) return { ok: true, url: GLOBE_URL, started: false };
      // Running, but started without permission to appear inside Noah: restart it if it's the globe's own server.
      if (!reclaim()) return { ok: false, url: GLOBE_URL, error: "The globe is already running (started some other way) and won't show inside Noah. Close it and press GLOBE again." };
      await sleep(1000);
    }
    if (!starting) starting = startNow().finally(() => { starting = null; });
    return starting;
  }

  function stop(): void {
    if (child && !child.killed) { log("[globe] stopping God's Eye View"); killTree(child); }
    child = null;
  }

  return { status, open, stop, ownsProcess: () => child !== null };
}
