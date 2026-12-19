// "What song is this?" — a short recording is matched against a music catalogue by a service
// outside this PC; this is the one place Noah sends audio away, and only after the owner asked a
// song question. Two services, tried in this order:
//   1. ShazamIO (song/identify.py in its own venv): free, no account, but it talks to Shazam's
//      app endpoint without permission, so it can stop working whenever Shazam changes something.
//   2. AudD (audd.io), with a key the owner adds as AUDD_API_TOKEN in .env: the official way,
//      used when the Shazam helper isn't installed or breaks.
// Nothing is stored; the clip is sent and dropped (a temporary file for the helper is deleted).
import { execFile } from "child_process";
import * as crypto from "crypto";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";

const AUDD_URL = "https://api.audd.io/";
// A clip is 10-20 seconds; anything much bigger than this is not a clip.
export const MAX_SONG_BYTES = 10 * 1024 * 1024;

// Single line on purpose: distill/intentcheck.ts reads it out of this file.
export const SONG_TRIGGER_PATTERN = /\b(?:what(?:'s| is)\s+(?:this|that)\s+(?:song|tune|track|music)(?:\s+called)?|(?:what|which)\s+(?:song|tune|track)\s+(?:is\s+)?(?:this|that|playing)|(?:what|which)\s+(?:song|tune|track)\s+(?:this|that)\s+is|what(?:'s| is)\s+playing\s+(?:right\s+)?now|(?:name|identify|recogni[sz]e)\s+(?:this|that)\s+(?:song|tune|track)|who\s+(?:sings|sang|plays|is singing|is playing)\s+(?:this|that)|who(?:'s| is)\s+this\s+(?:song\s+)?by|shazam|(?:the\s+)?name\s+of\s+(?:this|that)\s+(?:song|tune|track))\b/i;

export interface Song {
  title: string;
  artist: string;
  album: string | null;
  year: string | null;
  link: string | null;
}

export type SongOutcome =
  | { ok: true; song: Song; via?: "shazam" | "audd" }
  | { ok: false; kind: "no-match" | "no-key" | "bad-key" | "limit" | "unreadable" | "network" | "error"; detail: string };

type FetchLike = (url: string, init: any) => Promise<{ ok: boolean; status: number; json: () => Promise<any> }>;

// AudD answers {status:"success", result: {...} | null} or {status:"error", error:{error_code, error_message}}.
export function parseAuddReply(body: any): SongOutcome {
  if (!body || typeof body !== "object") return { ok: false, kind: "error", detail: "AudD sent back something I couldn't read." };
  if (body.status === "error") {
    const message = String(body.error?.error_message ?? "unknown error");
    const lower = message.toLowerCase();
    if (/token|api[_ ]key|unauthori[sz]ed/.test(lower)) return { ok: false, kind: "bad-key", detail: message };
    if (/limit|quota|subscription|balance|payment/.test(lower)) return { ok: false, kind: "limit", detail: message };
    if (/fingerprint|too (short|small|large|big)|audio|file|format|decode|read/.test(lower)) return { ok: false, kind: "unreadable", detail: message };
    return { ok: false, kind: "error", detail: message };
  }
  const r = body.result;
  if (!r || typeof r !== "object") return { ok: false, kind: "no-match", detail: "" };
  const title = typeof r.title === "string" ? r.title.trim() : "";
  const artist = typeof r.artist === "string" ? r.artist.trim() : "";
  if (!title) return { ok: false, kind: "no-match", detail: "" };
  const year = typeof r.release_date === "string" && /^\d{4}/.test(r.release_date) ? r.release_date.slice(0, 4) : null;
  const album = typeof r.album === "string" && r.album.trim() && r.album.trim().toLowerCase() !== title.toLowerCase() ? r.album.trim() : null;
  const link = typeof r.song_link === "string" && /^https:\/\//.test(r.song_link) ? r.song_link : null;
  return { ok: true, song: { title, artist: artist || "an artist I couldn't read", album, year, link } };
}

export async function recognizeSong(
  audio: Buffer,
  mimeType: string,
  opts: { token: string | undefined; fetchImpl?: FetchLike; timeoutMs?: number }
): Promise<SongOutcome> {
  const token = opts.token?.trim();
  if (!token) return { ok: false, kind: "no-key", detail: "" };
  if (audio.length < 2000) return { ok: false, kind: "unreadable", detail: "the recording was empty" };
  if (audio.length > MAX_SONG_BYTES) return { ok: false, kind: "unreadable", detail: "the recording was too big" };

  const form = new FormData();
  form.append("api_token", token);
  form.append("file", new Blob([new Uint8Array(audio)], { type: mimeType }), `clip.${extensionFor(mimeType)}`);
  const doFetch = opts.fetchImpl ?? (fetch as unknown as FetchLike);
  try {
    const res = await doFetch(AUDD_URL, { method: "POST", body: form, signal: AbortSignal.timeout(opts.timeoutMs ?? 25_000) });
    const body = await res.json().catch(() => null);
    if (!body && !res.ok) return { ok: false, kind: "network", detail: `AudD answered HTTP ${res.status}` };
    return parseAuddReply(body);
  } catch (err: any) {
    // Never include the token: fetch errors can echo the request.
    return { ok: false, kind: "network", detail: String(err?.name === "TimeoutError" ? "AudD took too long to answer" : "I couldn't reach AudD") };
  }
}

function extensionFor(mimeType: string): string {
  const m = mimeType.toLowerCase();
  if (m.includes("wav")) return "wav";
  if (m.includes("ogg") || m.includes("opus")) return "ogg";
  if (m.includes("webm")) return "webm";
  if (m.includes("mp4") || m.includes("m4a") || m.includes("aac")) return "m4a";
  if (m.includes("mpeg") || m.includes("mp3")) return "mp3";
  return "wav";
}

// ---- ShazamIO, through the small Python helper ----

export type ShazamAnswer = { match: Song | null } | { error: string };
export type ShazamRunner = (audio: Buffer, mimeType: string) => Promise<ShazamAnswer>;

// The helper's one line of JSON: {"match": {...}}, {"match": null} or {"error": "..."}.
export function parseShazamHelperOutput(line: string): ShazamAnswer {
  let body: any;
  try { body = JSON.parse(line); } catch { return { error: "the Shazam helper gave an answer I couldn't read" }; }
  if (!body || typeof body !== "object") return { error: "the Shazam helper gave an answer I couldn't read" };
  if (typeof body.error === "string") return { error: body.error.slice(0, 200) };
  const m = body.match;
  if (!m || typeof m !== "object" || typeof m.title !== "string" || !m.title.trim()) return { match: null };
  const text = (v: unknown) => (typeof v === "string" && v.trim() ? v.trim() : null);
  const title = m.title.trim();
  const album = text(m.album);
  return {
    match: {
      title,
      artist: text(m.artist) ?? "an artist I couldn't read",
      album: album && album.toLowerCase() !== title.toLowerCase() ? album : null,
      year: typeof m.year === "string" && /^\d{4}$/.test(m.year) ? m.year : null,
      link: typeof m.link === "string" && /^https:\/\//.test(m.link) ? m.link : null,
    },
  };
}

// Runs the helper on a temporary copy of the clip (deleted afterwards, whatever happens).
export function makeShazamRunner(python: string, script: string, timeoutMs = 40_000): ShazamRunner {
  return async (audio, mimeType) => {
    const file = path.join(os.tmpdir(), `noah-song-${crypto.randomUUID()}.${extensionFor(mimeType)}`);
    try {
      fs.writeFileSync(file, audio);
      const stdout = await new Promise<string>((resolve, reject) => {
        execFile(python, [script, file], { timeout: timeoutMs, windowsHide: true, maxBuffer: 1 << 20 }, (err, out) => err ? reject(err) : resolve(out));
      });
      return parseShazamHelperOutput(stdout.trim().split(/\r?\n/).pop() ?? "");
    } catch (err: any) {
      return { error: err?.killed ? "the Shazam helper took too long" : "the Shazam helper couldn't run" };
    } finally {
      fs.rmSync(file, { force: true });
    }
  };
}

// The helper, if it has been installed (song/venv with shazamio in it); null when it hasn't.
export function shazamHelper(rootDir: string = __dirname): ShazamRunner | null {
  const python = path.join(rootDir, "song", "venv", process.platform === "win32" ? path.join("Scripts", "python.exe") : path.join("bin", "python"));
  const script = path.join(rootDir, "song", "identify.py");
  return fs.existsSync(python) && fs.existsSync(script) ? makeShazamRunner(python, script) : null;
}

export function songServiceReady(token: string | undefined, shazam: ShazamRunner | null): boolean {
  return !!token?.trim() || shazam !== null;
}

// Free Shazam first; AudD when the helper is missing or broke (not when Shazam simply didn't
// recognise it, which would just spend an AudD request on the same answer).
export async function identifySong(
  audio: Buffer,
  mimeType: string,
  opts: { token: string | undefined; shazam?: ShazamRunner | null; fetchImpl?: FetchLike; timeoutMs?: number }
): Promise<SongOutcome> {
  if (audio.length < 2000) return { ok: false, kind: "unreadable", detail: "the recording was empty" };
  if (audio.length > MAX_SONG_BYTES) return { ok: false, kind: "unreadable", detail: "the recording was too big" };

  let shazamProblem = "";
  if (opts.shazam) {
    const answer = await opts.shazam(audio, mimeType);
    if ("match" in answer) {
      return answer.match ? { ok: true, song: answer.match, via: "shazam" } : { ok: false, kind: "no-match", detail: "" };
    }
    shazamProblem = answer.error;
  }
  if (opts.token?.trim()) {
    const outcome = await recognizeSong(audio, mimeType, { token: opts.token, fetchImpl: opts.fetchImpl, timeoutMs: opts.timeoutMs });
    return outcome.ok ? { ...outcome, via: "audd" } : outcome;
  }
  if (shazamProblem) return { ok: false, kind: "error", detail: shazamProblem };
  return { ok: false, kind: "no-key", detail: "" };
}

// What Noah says. No links in here: the web page and Telegram add the link themselves, so a
// spoken reply never reads out a web address.
export function songReply(outcome: SongOutcome): string {
  if (outcome.ok) {
    const { title, artist, album, year } = outcome.song;
    const extra = [album ? `from ${album}` : "", year ?? ""].filter(Boolean).join(", ");
    return `That's "${title}" by ${artist}${extra ? ` (${extra})` : ""}.`;
  }
  switch (outcome.kind) {
    case "no-match": return "I couldn't place that one. Try again with the music closer to the microphone, for about fifteen seconds. Songs with a clear recording work best.";
    case "no-key": return "I can't name songs yet because no song service is set up. The README explains the free Shazam helper, or you can add an AudD key as AUDD_API_TOKEN in the .env file. Then restart me.";
    case "bad-key": return "AudD didn't accept my key. Check AUDD_API_TOKEN in the .env file, and that the account at audd.io has an active trial or subscription.";
    case "limit": return "AudD says the limit on my key has been reached, so I can't name songs until that resets or you top it up.";
    case "unreadable": return `I couldn't use that recording (${outcome.detail || "it wasn't readable"}). Try again.`;
    case "network": return `I couldn't get an answer from AudD: ${outcome.detail}. Try again in a moment.`;
    default: return `AudD gave me an error: ${outcome.detail}`;
  }
}

// What Noah says after a song question, before the recording starts.
export const SONG_LISTEN_REPLY = "Listening. Hold the music near the microphone for about twelve seconds.";
export const SONG_TELEGRAM_REPLY = "Send me a voice note of the music, about ten to twenty seconds, and I'll tell you what it is.";
