// Runs models over the test set (distill/data/eval.json) and reports how
// many of each job they get right, and how fast.
//
//   npx tsx distill/bakeoff.ts qwen3.5:4b qwen3.8:27b
//   npx tsx distill/bakeoff.ts --think qwen3.8:27b     (let it reason first)
//
// Full per-case results go to distill/data/bakeoff/<model>.json.
import fs from "fs";
import path from "path";
import { Case, JOBS, JobName, OLLAMA_URL, interpret, runModel, score } from "./jobs";

const DATA_DIR = path.join(__dirname, "data");
const OUT_DIR = path.join(DATA_DIR, "bakeoff");

async function unload(model: string) {
  await fetch(OLLAMA_URL, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model, keep_alive: 0 }) }).catch(() => {});
}

async function main() {
  const args = process.argv.slice(2);
  const think = args.includes("--think");
  const models = args.filter(a => !a.startsWith("--"));
  if (!models.length) throw new Error("name at least one model");

  const cases: Case[] = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "eval.json"), "utf8"));
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const summary: string[] = [];

  for (const model of models) {
    const label = model + (think ? " (thinking)" : "");
    console.log(`\n=== ${label} ===`);
    const results: any[] = [];
    const byJob: Record<string, { ok: number; n: number; ms: number }> = {};
    let errors = 0;

    // Load it once first so the first case's timing isn't load time.
    await runModel(model, "Say OK.", 5, 0, false).catch(() => {});

    for (const c of cases) {
      const spec = JOBS[c.job as JobName];
      let raw = "", ms = 0, verdict: { ok: boolean; why?: string };
      try {
        const r = await runModel(model, spec.prompt(c), spec.numPredict, spec.temperature, think);
        raw = r.text; ms = r.ms;
        verdict = score(c, interpret(c, raw));
      } catch (err: any) {
        errors++;
        verdict = { ok: false, why: `error: ${err.message}` };
      }
      const j = (byJob[c.job] ??= { ok: 0, n: 0, ms: 0 });
      j.n++; j.ms += ms; if (verdict.ok) j.ok++;
      results.push({ job: c.job, message: c.message, topic: c.topic, gold: c.gold, raw, ms, ...verdict });
      if (!verdict.ok) console.log(`  ✗ [${c.job}] ${c.message.slice(0, 70)} — ${verdict.why}`);
      if (errors >= 5 && errors === results.length) { console.log("  stopping: every call is failing"); break; }
    }
    await unload(model);

    const total = Object.values(byJob).reduce((a, j) => ({ ok: a.ok + j.ok, n: a.n + j.n, ms: a.ms + j.ms }), { ok: 0, n: 0, ms: 0 });
    const line = `${label.padEnd(36)} ${String(total.ok).padStart(3)}/${total.n} (${Math.round(100 * total.ok / total.n)}%)  avg ${Math.round(total.ms / total.n)} ms  | ` +
      Object.entries(byJob).map(([k, j]) => `${k} ${j.ok}/${j.n}`).join("  ");
    console.log(line);
    summary.push(line);
    fs.writeFileSync(path.join(OUT_DIR, `${model.replace(/[:/]/g, "_")}${think ? "-think" : ""}.json`), JSON.stringify({ model, think, byJob, results }, null, 2));
  }

  console.log("\n=== SUMMARY ===\n" + summary.join("\n"));
}

main().catch(err => { console.error(err); process.exit(1); });
