// Saving what Noah can't get back (facts, conversations, lessons) without
// losing it to a bad write: whole-file swaps, backups, and an unreadable file
// set aside instead of being written over.
import * as fs from "fs";
import path from "path";

const stamp = () => new Date().toISOString().replace(/[:.]/g, "-");
const parses = (text: string) => {
  try {
    JSON.parse(text.replace(/^﻿/, ""));
    return true;
  } catch {
    return false;
  }
};

// Write a temporary file first and swap it in, so a crash or power cut
// mid-save leaves the old file, not half of the new one.
export function writeFileSafely(file: string, content: string): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, content, "utf8");
  const fd = fs.openSync(tmp, "r+");
  try {
    fs.fsyncSync(fd);
  } finally {
    fs.closeSync(fd);
  }
  for (let attempt = 1; ; attempt++) {
    try {
      fs.renameSync(tmp, file);
      return;
    } catch {
      // Windows refuses while something else (antivirus, a sync tool) has the
      // file open. Wait a moment; if it stays that way, write in place.
      if (attempt >= 5) break;
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20 * attempt);
    }
  }
  fs.writeFileSync(file, content, "utf8");
  fs.rmSync(tmp, { force: true });
}

// Newest last.
export function listBackups(file: string, dir: string): string[] {
  const base = `${path.basename(file, ".json")}.`;
  try {
    return fs.readdirSync(dir).filter(f => f.startsWith(base) && f.endsWith(".json")).sort().map(f => path.join(dir, f));
  } catch {
    return [];
  }
}

// Keeps a copy of the file as it is now (only if it's readable and differs
// from the last copy), and drops the oldest beyond `keep`.
export function backupJson(file: string, dir: string, keep = 30): void {
  let content: string;
  try {
    content = fs.readFileSync(file, "utf8");
  } catch {
    return;
  }
  if (!parses(content)) return;
  const existing = listBackups(file, dir);
  const newest = existing[existing.length - 1];
  if (newest && fs.readFileSync(newest, "utf8") === content) return;
  writeFileSafely(path.join(dir, `${path.basename(file, ".json")}.${stamp()}.json`), content);
  for (const old of listBackups(file, dir).slice(0, -keep)) fs.rmSync(old, { force: true });
}

// The file's JSON. If it's there but unreadable it is renamed to
// <file>.broken-<time> (never written over) and, with a backup folder, the
// newest good backup is put back. A file that isn't there gives data
// undefined; a file that can't be opened at all throws, so no caller mistakes
// it for an empty one.
export function loadJsonSafely(file: string, backupDir?: string): { data: any; recovered: "backup" | "set-aside" | null } {
  let text: string;
  try {
    text = fs.readFileSync(file, "utf8");
  } catch (err: any) {
    if (err.code === "ENOENT") return { data: undefined, recovered: null };
    throw err;
  }
  if (parses(text)) return { data: JSON.parse(text.replace(/^﻿/, "")), recovered: null };

  const aside = `${file}.broken-${stamp()}`;
  fs.renameSync(file, aside);
  console.error(`[storage] ${file} couldn't be read — kept as ${aside}`);
  for (const backup of backupDir ? listBackups(file, backupDir).reverse() : []) {
    const saved = fs.readFileSync(backup, "utf8");
    if (!parses(saved)) continue;
    writeFileSafely(file, saved);
    console.error(`[storage] ${file} restored from ${backup}`);
    return { data: JSON.parse(saved.replace(/^﻿/, "")), recovered: "backup" };
  }
  return { data: undefined, recovered: "set-aside" };
}

// A long conversation trimmed to fit in a prompt: the beginning and the end,
// saying how much was left out of the middle. Short ones come back unchanged.
export function clipForRecall(lines: string[], maxChars: number): string[] {
  if (lines.reduce((n, l) => n + l.length + 1, 0) <= maxChars) return lines;
  const short = lines.map(l => (l.length > 600 ? `${l.slice(0, 600)}…` : l));
  if (short.reduce((n, l) => n + l.length + 1, 0) <= maxChars) return short;

  let head = 0, used = 0;
  while (head < short.length && used + short[head].length + 1 <= maxChars / 3) used += short[head++].length + 1;
  let tail = short.length;
  while (tail > head && used + short[tail - 1].length + 1 <= maxChars) used += short[--tail].length + 1;
  return [...short.slice(0, head), `[… ${tail - head} lines from the middle of this conversation left out …]`, ...short.slice(tail)];
}
