// The private-mode audit: what could leave this PC, and what has. Three views, none of which sends anything:
//  1. the outside hosts the Noah server itself has contacted since it started (trace.ts keeps host names and counts only),
//  2. every outside address the web page refers to (these load in the BROWSER, so the server can't see them),
//  3. a snapshot of the open connections held by Noah's own processes (and Ollama) to anything outside this PC.
// Plus a plain list of the features that need the internet, and whether each is switched on.

import * as fs from "fs";
import * as path from "path";
import { execFile } from "child_process";
import { HostUse, isLoopbackHost, outsideHostLog } from "./trace";
import { checkInstalled, globeDir } from "./globe";

export interface PageReference { host: string; files: string[] }
export interface Feature { name: string; goesTo: string; when: string; on: boolean }
export interface OpenConnection { process: string; remote: string; state: string; guess?: string }

// Telegram's published address ranges, so the bridge's connection isn't just a bare number.
const TELEGRAM_RANGES: [number, number][] = [["149.154.160.0", 20], ["91.108.4.0", 22], ["91.108.8.0", 22], ["91.108.12.0", 22], ["91.108.16.0", 22], ["91.108.56.0", 22]]
  .map(([ip, bits]) => [ipNumber(ip as string), bits as number]);
function ipNumber(ip: string): number {
  return ip.split(".").reduce((n, part) => n * 256 + Number(part), 0);
}
export function guessRemote(address: string): string | undefined {
  if (!/^\d+\.\d+\.\d+\.\d+$/.test(address)) return undefined;
  const n = ipNumber(address);
  const inRange = TELEGRAM_RANGES.some(([base, bits]) => Math.floor(n / 2 ** (32 - bits)) === Math.floor(base / 2 ** (32 - bits)));
  return inRange ? "Telegram" : undefined;
}
export interface AuditReport {
  serverContacted: (HostUse & { why: string })[];
  pageReferences: PageReference[];
  offlineReadyPage: boolean;
  features: Feature[];
  connections: OpenConnection[] | null;      // null: couldn't take the snapshot
  note: string;
}

const KNOWN_HOSTS: [RegExp, string][] = [
  [/(^|\.)open-meteo\.com$/, "weather forecasts and finding the place you asked about (only when you ask about the weather)"],
  [/^api\.telegram\.org$/, "the Telegram bridge (only if you set it up)"],
  [/(^|\.)audd\.io$/, "naming a song with AudD (only after you ask \"what song is this?\", and only if a key is set)"],
  [/(^|\.)huggingface\.co$|(^|\.)hf\.co$/, "downloading AI models the first time they're used"],
  [/(^|\.)github(usercontent)?\.com$/, "checking or downloading from GitHub"],
];
export function whyHost(host: string): string {
  return KNOWN_HOSTS.find(([re]) => re.test(host))?.[1] ?? "a web page or file Noah was asked to read (research, agent mode or a link you gave him)";
}

// Outside addresses in a web page's source. XML namespaces and plain text in comments aren't loads, so only
// the places a browser really fetches from are counted: src, href, url(...), import and fetch(...).
export function outsideAddresses(source: string): string[] {
  const found = new Set<string>();
  const re = /(?:\bsrc|\bhref|\bposter|\baction)\s*=\s*["'](https?:\/\/[^"']+)["']|url\(\s*["']?(https?:\/\/[^)"']+)|\bimport\s*(?:\(|[^;]*?from)\s*["'](https?:\/\/[^"']+)["']|\bfetch\(\s*["'`](https?:\/\/[^"'`]+)/g;
  for (let m = re.exec(source); m; m = re.exec(source)) {
    const url = m[1] ?? m[2] ?? m[3] ?? m[4];
    try {
      const host = new URL(url).hostname;
      if (!isLoopbackHost(host) && !/(^|\.)w3\.org$/.test(host)) found.add(host);
    } catch { /* not a URL */ }
  }
  return [...found];
}

export function scanPage(publicDir: string, files: string[] = ["index.html", "orb.js", "echoguard.js"]): PageReference[] {
  const byHost = new Map<string, Set<string>>();
  for (const f of files) {
    let text = "";
    try { text = fs.readFileSync(path.join(publicDir, f), "utf8"); } catch { continue; }
    for (const host of outsideAddresses(text)) {
      if (!byHost.has(host)) byHost.set(host, new Set());
      byHost.get(host)!.add(f);
    }
  }
  return [...byHost.entries()].map(([host, fs_]) => ({ host, files: [...fs_] })).sort((a, b) => a.host.localeCompare(b.host));
}

// Is email switched on in Settings (settings.json)?
function emailOn(root: string): boolean {
  try { return JSON.parse(fs.readFileSync(path.join(root, "settings.json"), "utf8")).emailEnabled === true; } catch { return false; }
}

export function featureList(env: NodeJS.ProcessEnv, root: string, exists: (p: string) => boolean = fs.existsSync): Feature[] {
  return [
    { name: "Web search", goesTo: "the search engines your local SearXNG (in Docker) asks on Noah's behalf: Noah only talks to it on this PC, so its outgoing requests can't be listed here", when: "when a question needs the web", on: true },
    { name: "Weather", goesTo: "Open-Meteo (the place name and nothing else)", when: "when you ask about the weather", on: true },
    { name: "Reading web pages", goesTo: "whatever site a research report, agent task or link points at", when: "when you ask for research or give a link", on: true },
    { name: "What song is this?", goesTo: "Shazam (from the helper on this PC); AudD only if a key is set", when: "only after you ask, and only the short clip", on: exists(path.join(root, "song", "venv")) || !!env.AUDD_API_TOKEN },
    { name: "Telegram bridge", goesTo: "Telegram's servers (your messages go through them)", when: "whenever the bridge is running", on: !!env.TELEGRAM_BOT_TOKEN },
    { name: "Downloading AI models", goesTo: "Hugging Face", when: "the first time a model is used, then never again", on: true },
    { name: "Email (read only)", goesTo: "nothing from Noah: he reads Thunderbird's copy on this PC. Thunderbird itself connects to your mail provider", when: "when you ask about your email", on: emailOn(root) },
    { name: "Globe (God's Eye View)", goesTo: "dozens of public data providers (flights, ships, satellites, map imagery), asked by the globe's own page (shown inside Noah's window, but not Noah's code)", when: "only while the globe is open", on: checkInstalled(globeDir(env, root), exists).ok },
  ];
}

// Open connections of Noah's own processes and Ollama to anything that isn't this PC. Windows only; best effort.
const SNAPSHOT_SCRIPT = `
$ErrorActionPreference = 'Stop'
$procs = @{}
Get-CimInstance Win32_Process | ForEach-Object { $procs[[int]$_.ProcessId] = $_ }
$root = $env:NOAH_ROOT
$globe = $env:NOAH_GLOBE_DIR
Get-NetTCPConnection -State Established | Where-Object {
  $_.RemoteAddress -notmatch '^(127\\.|::1$|0\\.0\\.0\\.0|::$|fe80:)'
} | ForEach-Object {
  $p = $procs[[int]$_.OwningProcess]
  if ($p -and (($p.CommandLine -and $p.CommandLine.Contains($root)) -or ($p.ExecutablePath -and $p.ExecutablePath.Contains($root)) -or ($globe -and $p.CommandLine -and $p.CommandLine.Contains($globe)) -or $p.Name -match '^ollama')) {
    [pscustomobject]@{ process = $p.Name; remote = "$($_.RemoteAddress):$($_.RemotePort)"; state = [string]$_.State }
  }
} | Select-Object -First 60 | ConvertTo-Json -Compress
`;

export function snapshotConnections(root: string): Promise<OpenConnection[] | null> {
  return new Promise((resolve) => {
    execFile("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", SNAPSHOT_SCRIPT], { timeout: 12000, windowsHide: true, env: { ...process.env, NOAH_ROOT: root, NOAH_GLOBE_DIR: globeDir(process.env, root) } }, (err, stdout) => {
      if (err) return resolve(null);
      try {
        const text = String(stdout).trim();
        if (!text) return resolve([]);
        const parsed = JSON.parse(text);
        const list: OpenConnection[] = Array.isArray(parsed) ? parsed : [parsed];
        resolve(list.map(c => ({ ...c, guess: guessRemote(String(c.remote).replace(/:\d+$/, "")) })));
      } catch { resolve(null); }
    });
  });
}

export async function buildReport(root: string, env: NodeJS.ProcessEnv = process.env, withConnections = true): Promise<AuditReport> {
  const pageReferences = scanPage(path.join(root, "public"));
  return {
    serverContacted: outsideHostLog().map(h => ({ ...h, why: whyHost(h.host) })),
    pageReferences,
    offlineReadyPage: pageReferences.length === 0,
    features: featureList(env, root),
    connections: withConnections ? await snapshotConnections(root) : null,
    note: "Nothing here sends anything. \"Contacted\" lists only hosts, never what was sent. Web search leaves through your SearXNG container, so the search engines it asks aren't visible from here.",
  };
}
