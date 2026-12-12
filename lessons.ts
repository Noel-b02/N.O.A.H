// What Noah has been taught by being corrected: "that's not what I meant"
// after he sorted a message wrongly. Each lesson is the message, the label
// he gave it, and the label it should have had. The few most like a new
// message go into the intent labeller's prompt as examples, so a correction
// works from the next message on, with no retraining. Only ever changes how
// a message is read: the admin checks and keyword guards are untouched.
//
// Kept in lessons.json (git-ignored: it holds the user's own words).
import { writeFileSafely, loadJsonSafely } from "./storage";

export interface Lesson {
  message: string;
  wrong: string;
  right: string;
  at: string;
}

const MAX_LESSONS = 200;
const MAX_MESSAGE_CHARS = 200;

const STOPWORDS = new Set([
  "the", "and", "you", "your", "are", "was", "for", "that", "this", "with", "have", "has", "not", "but", "what", "can", "will", "just", "about",
  "from", "they", "them", "its", "his", "her", "our", "who", "how", "why", "when", "where", "all", "any", "had", "did", "does", "get", "got", "let",
  "she", "him", "out", "now", "then", "than", "too", "very", "would", "could", "should", "been", "being", "were", "into", "over", "also", "some",
]);

function words(text: string): Set<string> {
  const out = new Set<string>();
  for (const w of text.toLowerCase().match(/[a-z0-9']+/g) ?? []) {
    const bare = w.replace(/'s$/, "").replace(/'/g, "");
    if (bare.length >= 3 && !STOPWORDS.has(bare)) out.add(bare);
  }
  return out;
}

// How alike two messages are, 0 to 1 (cosine on their meaningful words), and
// how many words they share.
export function likeness(a: string, b: string): { score: number; shared: number } {
  const wa = words(a), wb = words(b);
  if (wa.size === 0 || wb.size === 0) return { score: 0, shared: 0 };
  let shared = 0;
  for (const w of wa) if (wb.has(w)) shared++;
  return { score: shared / Math.sqrt(wa.size * wb.size), shared };
}

// "voice recognition as a soft guard" -> CHAT (not VOICES), in a form the
// labeller can read as an example.
export function lessonLine(l: Lesson): string {
  return `- ${JSON.stringify(l.message)} -> ${l.right} (not ${l.wrong})`;
}

export function lessonStore(file = "lessons.json") {
  const load = (): Lesson[] => {
    try {
      const { data } = loadJsonSafely(file);
      return Array.isArray(data) ? data.filter(l => l && typeof l.message === "string" && typeof l.wrong === "string" && typeof l.right === "string") : [];
    } catch {
      return [];
    }
  };
  const save = (all: Lesson[]) => writeFileSafely(file, JSON.stringify(all, null, 2));

  return {
    all: load,

    // The same message taught again replaces the old lesson instead of piling up.
    add(l: { message: string; wrong: string; right: string }): "added" | "updated" {
      const all = load();
      const message = l.message.trim().slice(0, MAX_MESSAGE_CHARS);
      const same = all.findIndex(x => x.message.toLowerCase() === message.toLowerCase());
      const entry: Lesson = { message, wrong: l.wrong, right: l.right, at: new Date().toISOString() };
      if (same >= 0) all.splice(same, 1);
      all.push(entry);
      save(all.slice(-MAX_LESSONS));
      return same >= 0 ? "updated" : "added";
    },

    // The lessons most like this message, best first. Needs two shared
    // meaningful words (or all of a short message's), so one common word
    // doesn't pull in a lesson about something else.
    relevant(message: string, n = 3): Lesson[] {
      const needed = Math.min(2, words(message).size);
      if (needed === 0) return [];
      return load()
        .map(l => ({ l, ...likeness(message, l.message) }))
        .filter(x => x.shared >= needed && x.score >= 0.3)
        .sort((a, b) => b.score - a.score || b.l.at.localeCompare(a.l.at))
        .slice(0, n)
        .map(x => x.l);
    },

    forgetLast(): Lesson | null {
      const all = load();
      const last = all.pop() ?? null;
      if (last) save(all);
      return last;
    },

    // 1-based, in the order they were listed.
    forgetNumber(n: number): Lesson | null {
      const all = load();
      if (!Number.isInteger(n) || n < 1 || n > all.length) return null;
      const [gone] = all.splice(n - 1, 1);
      save(all);
      return gone;
    },

    forgetAll(): number {
      const count = load().length;
      if (count > 0) save([]);
      return count;
    },
  };
}
