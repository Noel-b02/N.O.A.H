// Step 3 of distillation: turn the two models' answers into training data.
//
//   npx tsx distill/build.ts              build train/valid files
//   npx tsx distill/build.ts --augment    also add "already known" memory
//                                         cases (then rerun label.ts + build)
//
// An example is kept when the teacher (qwen3.8) and the checker (gemma4)
// agree. Where they don't, it goes to disagreements.jsonl to be reviewed by
// hand — reviewed answers go in reviewed.json ({ "<index>": "<answer>" },
// "teacher" or "checker" to take that model's answer, or null to drop) and
// are used on the next build.
//
// Output (distill/data/): train.jsonl, valid.jsonl, disagreements.jsonl
import fs from "fs";
import path from "path";
import { Case, JOBS, interpret } from "./jobs";
import { labelFile, readInputs } from "./label";

const DATA_DIR = path.join(__dirname, "data");
const [TEACHER, CHECKER] = (process.env.DISTILL_LABELLERS ?? "qwen3.8:27b,gemma4:12b").split(",");
const MODEL_WORDS = /\b(compare|qwen[\w.:]*|gemma[\w.:]*|llama[\w.:]*|mistral[\w.:]*|phi\d*[\w.:]*|\d+b)\b/i;

function readLabels(model: string): Map<number, string> {
  const m = new Map<number, string>();
  const f = labelFile(model);
  if (fs.existsSync(f)) for (const l of fs.readFileSync(f, "utf8").split("\n").filter(Boolean)) { const x = JSON.parse(l); m.set(x.i, x.raw); }
  return m;
}

const low = (x: unknown) => String(x ?? "").toLowerCase().trim();
const words = (s: string) => new Set(low(s).split(/[^a-z0-9]+/).filter(w => w.length >= 3));

function sameMemory(a: any, b: any): boolean {
  if (a === false || b === false) return a === b;
  const va = low(a.value), vb = low(b.value);
  if (!va || !vb) return false;
  if (va.includes(vb) || vb.includes(va)) return true;
  const wb = words(vb);
  return [...words(va)].some(w => wb.has(w));
}

function canonSettings(x: any): any {
  if (x === false) return false;
  const out: any = {};
  for (const [k, v] of Object.entries(x)) if (v !== null && v !== undefined && v !== "") out[k] = (k === "mic" || k === "speaker") ? low(v) : v;
  return out;
}
function sameSettings(a: any, b: any): boolean {
  a = canonSettings(a); b = canonSettings(b);
  if (a === false || b === false) return a === b;
  const ka = Object.keys(a).sort(), kb = Object.keys(b).sort();
  if (ka.join() !== kb.join()) return false;
  return ka.every(k => (k === "mic" || k === "speaker") ? (a[k] === b[k] || (a[k] !== "default" && b[k] !== "default" && (a[k].includes(b[k]) || b[k].includes(a[k])))) : a[k] === b[k]);
}

function goodQuery(q: string): boolean {
  const n = q.split(/\s+/).filter(Boolean).length;
  return n >= 2 && n <= 10 && !/\b(noah|hey)\b/i.test(q) && !/["\n]/.test(q);
}
function goodCompare(q: string): boolean {
  return q.length > 0 && q.length < 400 && !MODEL_WORDS.test(q);
}

// The exact text the student should learn to output for this job.
function targetText(c: Case, raw: string): string | null {
  const v = interpret(c, raw);
  switch (c.job) {
    case "memory":
    case "memoryExplicit": {
      if (v?.invalid) return null;
      if (v === false) return `{"remember": false}`;
      return JSON.stringify({ remember: true, key: v.key, value: v.value, phrase: v.phrase });
    }
    case "settings": {
      if (v?.invalid) return null;
      if (v === false) return `{"settings": false}`;
      // The raw answer's own changes (Noah applies its speed correction
      // itself, so the student shouldn't learn the corrected form).
      const p = JSON.parse(raw.match(/\{[\s\S]*\}/)![0]);
      return JSON.stringify({ settings: true, changes: canonSettings(p.changes) });
    }
    case "followup": return v;
    case "searchQuery": return goodQuery(v) ? v : null;
    case "compare": return goodCompare(v) ? v : null;
  }
}

function agree(c: Case, a: string, b: string): boolean {
  const va = interpret(c, a), vb = interpret(c, b);
  if (va?.invalid || vb?.invalid) return false;
  switch (c.job) {
    case "memory": case "memoryExplicit": return sameMemory(va, vb);
    case "settings": return sameSettings(va, vb);
    case "followup": return va === vb;
    default: return true; // free text: no single right answer; quality-checked in targetText
  }
}

function main() {
  const augment = process.argv.includes("--augment");
  const inputs = readInputs();
  const teacher = readLabels(TEACHER), checker = readLabels(CHECKER);
  const reviewedFile = path.join(DATA_DIR, "reviewed.json");
  const reviewed: Record<string, string | null> = fs.existsSync(reviewedFile) ? JSON.parse(fs.readFileSync(reviewedFile, "utf8")) : {};

  const examples: { job: string; prompt: string; completion: string; i: number }[] = [];
  const disagreements: any[] = [];
  const stats: Record<string, { kept: number; disagree: number; bad: number; missing: number; noteConflict: number }> = {};
  const newInputs: Case[] = [];

  inputs.forEach((c, i) => {
    const s = (stats[c.job] ??= { kept: 0, disagree: 0, bad: 0, missing: 0, noteConflict: 0 });
    const t = teacher.get(i), k = checker.get(i);
    let completion: string | null = null;

    if (String(i) in reviewed) {
      // "teacher"/"checker" = that model's answer was right; null = drop the case.
      const r = reviewed[String(i)];
      completion = r === "teacher" ? targetText(c, t!) : r === "checker" ? targetText(c, k!) : r;
      if (completion === null) { s.bad++; return; }
    } else {
      if (t === undefined || k === undefined) { s.missing++; return; }
      if (!agree(c, t, k)) {
        s.disagree++;
        disagreements.push({ i, job: c.job, message: c.message, topic: c.topic, facts: c.facts, state: c.state, note: c.note, teacher: t, checker: k });
        return;
      }
      completion = targetText(c, t) ?? (c.job === "searchQuery" || c.job === "compare" ? targetText(c, k) : null);
      if (completion === null) { s.bad++; return; }
      // The writer said which way a follow-up case was meant to go; if both
      // models went the other way, a human should look.
      const expected = c.note?.match(/expect (FOLLOWUP|NEW)/)?.[1];
      if (c.job === "followup" && expected && expected !== completion) {
        s.noteConflict++;
        disagreements.push({ i, job: c.job, message: c.message, topic: c.topic, note: c.note, teacher: t, checker: k, reason: "both models disagree with the writer's intent" });
        return;
      }
    }

    s.kept++;
    examples.push({ job: c.job, prompt: JOBS[c.job].prompt(c), completion, i });

    // Same message, but the fact is already known: the right answer is then
    // to not offer it again.
    if (augment && c.job === "memory" && completion.startsWith(`{"remember":true`) && (c as any).recipe !== "aug-known") {
      const p = JSON.parse(completion);
      if (!(p.key in (c.facts ?? {})) && Math.random() < 0.35) newInputs.push({ ...c, facts: { ...(c.facts ?? {}), [p.key]: p.value }, recipe: "aug-known", note: "fact already known" } as any);
    }
  });

  if (augment && newInputs.length) {
    fs.appendFileSync(path.join(DATA_DIR, "inputs.jsonl"), newInputs.map(c => JSON.stringify(c)).join("\n") + "\n");
    console.log(`added ${newInputs.length} "already known" memory inputs — rerun label.ts, then build.ts`);
  }

  // 5% held out to watch for overfitting during training.
  const shuffled = examples.map(e => [Math.sin(e.i * 9301 + 49297) , e] as const).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  const nValid = Math.max(20, Math.round(shuffled.length * 0.05));
  const write = (f: string, xs: any[]) => fs.writeFileSync(path.join(DATA_DIR, f), xs.map(x => JSON.stringify(x)).join("\n") + (xs.length ? "\n" : ""));
  write("valid.jsonl", shuffled.slice(0, nValid));
  write("train.jsonl", shuffled.slice(nValid));
  write("disagreements.jsonl", disagreements);

  console.log("job            kept  disagree  bad  missing  writer-conflict");
  for (const [job, s] of Object.entries(stats)) console.log(`${job.padEnd(14)} ${String(s.kept).padStart(5)} ${String(s.disagree).padStart(9)} ${String(s.bad).padStart(4)} ${String(s.missing).padStart(8)} ${String(s.noteConflict).padStart(16)}`);
  console.log(`\ntrain ${shuffled.length - nValid}, valid ${nValid}, to review ${disagreements.length}`);
}

main();
