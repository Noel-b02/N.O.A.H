// Voice and chat control of this PC itself: volume, mute, screen brightness, lock, sleep.
//
//  - parseSystemCommand() reads a message into a command (or null). Strict on purpose: it only matches
//    something that is clearly an order about the PC, so a remark ("the volume was too loud at the gig")
//    or a question about how to do it never changes anything. Which MESSAGES are system requests at all
//    is decided by the 4B's SYSTEM label in server.ts; this is the keyword guard that also pulls out the number.
//  - Volume, mute and brightness just happen. Lock and sleep (anything that interrupts you or takes Noah
//    offline) ask first: needsConfirm() / confirmQuestion(), and nothing runs until the user says yes.
//    There is deliberately no shut down or restart: either would kill a job that is running.
//  - runSystemCommand() does the work through system/sysctl.ps1 (Windows' own interfaces, nothing to install).

import { execFile } from "child_process";
import * as path from "path";

export type SystemCommand =
  | { kind: "volume"; op: "get" | "set" | "up" | "down"; amount?: number }
  | { kind: "mute"; op: "mute" | "unmute" }
  | { kind: "brightness"; op: "get" | "set" | "up" | "down"; amount?: number }
  | { kind: "lock" }
  | { kind: "sleep" };

export const DEFAULT_STEP = 10;

const clamp = (n: number) => Math.max(0, Math.min(100, Math.round(n)));
const PC_WORD = "(?:pc|computer|laptop|machine|desktop|workstation|system)";

// A number the user said for a level: "30", "30%", "thirty percent" is not handled, only digits and a few words.
function levelAfter(text: string, re: RegExp): number | undefined {
  const m = text.match(re);
  if (!m) return undefined;
  const w = m[1].toLowerCase();
  if (/^\d/.test(w)) return clamp(Number(w));
  if (w === "half" || w === "halfway") return 50;
  if (w === "max" || w === "maximum" || w === "full" || w === "100") return 100;
  if (w === "min" || w === "minimum" || w === "zero" || w === "nothing") return 0;
  return undefined;
}

const TO_LEVEL = /\b(?:to|at)\s+(\d{1,3}|half(?:way)?|max(?:imum)?|full|min(?:imum)?|zero)\s*(?:%|percent)?/;
const NUMBER_BEFORE_NOUN = (noun: string) => new RegExp(`\\b(\\d{1,3})\\s*(?:%|percent)\\s*${noun}\\b`);
const UP = /\b(up|raise|increase|higher|louder|boost|bump|crank|brighter|brighten)\b/;
const DOWN = /\b(down|lower|decrease|reduce|quieter|softer|drop|dim|dimmer|darker|less)\b/;
const BY_AMOUNT = /\bby\s+(\d{1,3})\b/;
const QUESTION_START = /^(?:(?:hey|ok|okay)\s+)?(?:noah[\s,]+)?(?:how|why|when|where|which|who)\b/;

export function parseSystemCommand(message: string): SystemCommand | null {
  const text = message.toLowerCase().replace(/[“”"]/g, "").replace(/\s+/g, " ").trim();
  if (!text || text.length > 140) return null;
  if (QUESTION_START.test(text)) return null;                       // "how do I lock my pc?", "why is the volume low"
  if (/\b(?:function|script|code|python|javascript|typescript|program|api|class|variable)\b/.test(text)) return null;   // "write a function to set the volume to 50"
  const words = text.split(" ").length;

  // Lock and sleep: the PC must be named, so "go to sleep" or "lock in" aren't taken as orders.
  if (new RegExp(`\\block\\b[^.?!]{0,25}\\b(?:${PC_WORD}|screen)\\b`).test(text)) return { kind: "lock" };
  if (new RegExp(`\\b(?:put|send|set)\\b[^.?!]{0,25}\\b${PC_WORD}\\b[^.?!]{0,15}\\bto sleep\\b`).test(text)
    || new RegExp(`\\bsleep\\b[^.?!]{0,10}\\b(?:the |my )?${PC_WORD}\\b`).test(text)
    || new RegExp(`\\b${PC_WORD}\\b[^.?!]{0,10}\\bto sleep\\b`).test(text)) return { kind: "sleep" };

  // Mute: needs an object so "mute yourself" / "mute" (Noah's own spoken replies) stay with Settings.
  const muteObject = /\b(?:pc|computer|laptop|sound|audio|volume|speakers?|everything|the music|the tv)\b/;
  if (!/\b(?:yourself|your voice|replies|noah)\b/.test(text) && muteObject.test(text)) {
    if (/\bunmute\b/.test(text)) return { kind: "mute", op: "unmute" };
    if (/\bmute\b/.test(text)) return { kind: "mute", op: "mute" };
  }

  // Brightness
  if (/\bbrightness\b|\b(?:screen|display|monitor)\b/.test(text) || (words <= 6 && /\b(?:brighter|dimmer|darker|brighten)\b/.test(text))) {
    if (/\b(?:what'?s|what is|check|tell me|how bright)\b/.test(text) && /\bbright/.test(text)) return { kind: "brightness", op: "get" };
    const target = levelAfter(text, TO_LEVEL) ?? levelAfter(text, NUMBER_BEFORE_NOUN("(?:brightness)"));
    if (target !== undefined && /\bbright|\b(?:screen|display|monitor)\b/.test(text)) return { kind: "brightness", op: "set", amount: target };
    const by = Number(text.match(BY_AMOUNT)?.[1]);
    if (DOWN.test(text) && /\bbright|dim|dark|\b(?:screen|display|monitor)\b/.test(text)) return { kind: "brightness", op: "down", amount: Number.isFinite(by) ? clamp(by) : undefined };
    if (UP.test(text) && /\bbright|\b(?:screen|display|monitor)\b/.test(text)) return { kind: "brightness", op: "up", amount: Number.isFinite(by) ? clamp(by) : undefined };
  }

  // Volume
  const mentionsVolume = /\bvolume\b|\bsound level\b/.test(text);
  if (mentionsVolume || (words <= 5 && /\b(?:louder|quieter|softer)\b/.test(text))) {
    if (/\b(?:what'?s|what is|check|tell me|how loud)\b/.test(text) && mentionsVolume) return { kind: "volume", op: "get" };
    const target = levelAfter(text, TO_LEVEL) ?? levelAfter(text, NUMBER_BEFORE_NOUN("(?:volume)")) ?? levelAfter(text, /\bvolume\s+(\d{1,3})\b/);
    if (target !== undefined && mentionsVolume) return { kind: "volume", op: "set", amount: target };
    const by = Number(text.match(BY_AMOUNT)?.[1]);
    const amount = Number.isFinite(by) ? clamp(by) : undefined;
    if (DOWN.test(text)) return { kind: "volume", op: "down", amount };
    if (UP.test(text)) return { kind: "volume", op: "up", amount };
  }
  return null;
}

export const needsConfirm = (cmd: SystemCommand): boolean => cmd.kind === "lock" || cmd.kind === "sleep";

export function confirmQuestion(cmd: SystemCommand): string {
  return cmd.kind === "sleep"
    ? "Put the PC to sleep? I'll be offline until you wake it, and anything running stops. Say yes to confirm."
    : "Lock the PC now? Say yes to confirm.";
}

// --- doing it ---

export interface ScriptResult { ok: boolean; error?: string; volume?: number; muted?: boolean; brightness?: number }
export type ScriptRunner = (action: string, value?: string) => Promise<ScriptResult>;

const SCRIPT = path.join(__dirname, "system", "sysctl.ps1");

export const powershellRunner: ScriptRunner = (action, value) => new Promise((resolve) => {
  execFile(
    "powershell.exe",
    ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, action, ...(value !== undefined ? [value] : [])],
    { timeout: 20000, windowsHide: true },
    (err, stdout) => {
      const line = String(stdout).trim().split(/\r?\n/).filter(Boolean).pop() ?? "";
      try { resolve(JSON.parse(line) as ScriptResult); }
      catch { resolve({ ok: false, error: err ? String(err.message).split("\n")[0] : "no answer from the helper" }); }
    }
  );
});

const pct = (n: number) => `${n}%`;

export async function runSystemCommand(cmd: SystemCommand, run: ScriptRunner = powershellRunner): Promise<string> {
  switch (cmd.kind) {
    case "lock": {
      const r = await run("lock");
      return r.ok ? "Locking the PC." : `I couldn't lock the PC: ${r.error}.`;
    }
    case "sleep": {
      const r = await run("sleep");
      return r.ok ? "Putting the PC to sleep now. I'll be back when you wake it." : `I couldn't put the PC to sleep: ${r.error}.`;
    }
    case "mute": {
      const r = await run("mute-set", cmd.op === "mute" ? "1" : "0");
      if (!r.ok) return `I couldn't change the sound: ${r.error}.`;
      return r.muted ? "Muted." : `Unmuted. The volume is at ${pct(r.volume ?? 0)}.`;
    }
    case "volume": {
      const now = await run("volume-get");
      if (!now.ok || now.volume === undefined) return `I couldn't read the volume: ${now.error}.`;
      if (cmd.op === "get") return `The volume is at ${pct(now.volume)}${now.muted ? ", but the sound is muted" : ""}.`;
      const step = cmd.amount ?? DEFAULT_STEP;
      const target = cmd.op === "set" ? clamp(cmd.amount ?? now.volume) : clamp(now.volume + (cmd.op === "up" ? step : -step));
      const r = await run("volume-set", String(target));
      if (!r.ok) return `I couldn't change the volume: ${r.error}.`;
      return `Volume ${cmd.op === "set" ? "set to" : cmd.op === "up" ? "up to" : "down to"} ${pct(r.volume ?? target)}.${r.muted ? " (The sound is still muted, though.)" : ""}`;
    }
    case "brightness": {
      const now = await run("brightness-get");
      if (!now.ok || now.brightness === undefined) return `I couldn't change the brightness: ${now.error}.`;
      if (cmd.op === "get") return `The screen brightness is at ${pct(now.brightness)}.`;
      const step = cmd.amount ?? DEFAULT_STEP;
      const target = cmd.op === "set" ? clamp(cmd.amount ?? now.brightness) : clamp(now.brightness + (cmd.op === "up" ? step : -step));
      const r = await run("brightness-set", String(target));
      if (!r.ok) return `I couldn't change the brightness: ${r.error}.`;
      return `Brightness ${cmd.op === "set" ? "set to" : cmd.op === "up" ? "up to" : "down to"} ${pct(r.brightness ?? target)}.`;
    }
  }
}
