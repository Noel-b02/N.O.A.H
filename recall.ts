// Finding past talk by what it was about, not only the exact word: "my job"
// finds a chat that only said "work". Each exchange (what was said and the
// reply) is turned into numbers by a local embedding model, and a question is
// compared with them.
//
// Only the numbers are kept (recall-index.json, filed by a fingerprint of the
// text), never a second copy of the words: delete a conversation and it can't
// be found this way either.
import * as fs from "fs";
import { createHash } from "crypto";
import { writeFileSafely, loadJsonSafely } from "./storage";

export interface Session {
  date: string; // ISO time the conversation was filed
  lines: string[]; // "User: ...", "Assistant: ..."
}

export interface Found {
  date: string;
  lines: string[];
  score: number;
}

const MAX_CHUNK_CHARS = 1500;
const BATCH = 32;

// One exchange per chunk: a "User" line and the replies after it. Lines with
// nothing said by the user before them (greetings at the door) aren't
// indexed. `skip` leaves out lines that would only get in the way.
export function exchanges(lines: string[], skip: (line: string) => boolean = () => false): string[][] {
  const out: string[][] = [];
  let current: string[] | null = null;
  for (const line of lines) {
    if (line.startsWith("User")) {
      current = skip(line) ? null : [line];
      if (current) out.push(current);
    } else if (current && !skip(line)) {
      current.push(line);
    }
  }
  return out;
}

const textOf = (chunk: string[]) => chunk.join("\n").slice(0, MAX_CHUNK_CHARS);
const fingerprint = (text: string) => createHash("sha1").update(text).digest("base64url");

function unit(v: number[]): Float32Array {
  const out = Float32Array.from(v);
  let sum = 0;
  for (const x of out) sum += x * x;
  const length = Math.sqrt(sum) || 1;
  for (let i = 0; i < out.length; i++) out[i] /= length;
  return out;
}
const dot = (a: Float32Array, b: Float32Array) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
};
const pack = (v: Float32Array) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64");
const unpack = (s: string) => new Float32Array(new Uint8Array(Buffer.from(s, "base64")).buffer);

export function createRecall(opts: {
  file: string;
  model: string;
  embed: (texts: string[]) => Promise<number[][]>;
  skip?: (line: string) => boolean;
}) {
  let cache: Map<string, Float32Array> | null = null;
  let queue: Promise<unknown> = Promise.resolve();

  const load = (): Map<string, Float32Array> => {
    if (cache) return cache;
    cache = new Map();
    try {
      const { data } = loadJsonSafely(opts.file);
      // vectors from another model can't be compared: start over
      if (data?.model === opts.model) for (const [key, value] of Object.entries(data.vectors ?? {})) cache.set(key, unpack(value as string));
    } catch {
      // unreadable for now: rebuilt in memory
    }
    return cache;
  };
  const save = () => {
    const vectors: Record<string, string> = {};
    for (const [key, value] of load()) vectors[key] = pack(value);
    writeFileSafely(opts.file, JSON.stringify({ model: opts.model, vectors }));
  };

  // Embeds whatever isn't in the cache yet. One at a time, so the background
  // build and a question asked meanwhile don't do the same work twice.
  const ensure = (texts: string[]): Promise<number> => {
    const run = async () => {
      const have = load();
      const missing = [...new Set(texts)].filter(t => !have.has(fingerprint(t)));
      for (let i = 0; i < missing.length; i += BATCH) {
        const batch = missing.slice(i, i + BATCH);
        const vectors = await opts.embed(batch.map(t => `search_document: ${t}`));
        batch.forEach((t, j) => have.set(fingerprint(t), unit(vectors[j])));
      }
      return missing.length;
    };
    const next = queue.then(run, run);
    queue = next.catch(() => {});
    return next;
  };

  const chunksOf = (sessions: Session[]) =>
    sessions.flatMap(s => exchanges(s.lines, opts.skip).map(lines => ({ date: s.date, lines, text: textOf(lines) })));

  return {
    // Brings the index up to date with these (all) conversations and forgets
    // the vectors of anything that's gone.
    async index(sessions: Session[]): Promise<{ added: number; removed: number; total: number }> {
      const chunks = chunksOf(sessions);
      const added = await ensure(chunks.map(c => c.text));
      const have = load();
      const wanted = new Set(chunks.map(c => fingerprint(c.text)));
      let removed = 0;
      for (const key of [...have.keys()]) if (!wanted.has(key)) { have.delete(key); removed++; }
      if (added || removed || !fs.existsSync(opts.file)) save();
      return { added, removed, total: have.size };
    },

    // The exchanges closest in meaning to the question, oldest first. Only
    // those scoring at least `floor`, and within `margin` of the best one.
    async search(question: string, sessions: Session[], { floor = 0.6, margin = 0.08, max = 6 } = {}): Promise<Found[]> {
      const chunks = chunksOf(sessions);
      if (chunks.length === 0) return [];
      if (await ensure(chunks.map(c => c.text))) save();
      const q = unit((await opts.embed([`search_query: ${question}`]))[0]);
      const have = load();
      const seen = new Set<string>();
      const scored = chunks
        .map(c => ({ ...c, score: dot(q, have.get(fingerprint(c.text))!) }))
        .sort((a, b) => b.score - a.score || b.date.localeCompare(a.date))
        .filter(c => !seen.has(c.text.toLowerCase()) && seen.add(c.text.toLowerCase()));
      const best = scored[0]?.score ?? 0;
      return scored
        .filter(c => c.score >= floor && c.score >= best - margin)
        .slice(0, max)
        .sort((a, b) => a.date.localeCompare(b.date))
        .map(({ date, lines, score }) => ({ date, lines, score }));
    },
  };
}
