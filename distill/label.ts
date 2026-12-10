// Step 2 of distillation: get answers for every training input.
//
//   npx tsx distill/label.ts            (resumes if interrupted)
//
// The teacher (qwen3.8:27b, best in the bake-off) answers every input in
// distill/data/inputs.jsonl, then a second model (gemma4:12b, runner-up)
// answers the same ones as a check. Both answers are kept raw; build.ts
// decides which examples are trustworthy enough to train on.
//
// All of one model, then all of the other, so each big model loads once.
// Output: distill/data/labels-<model>.jsonl, one line per input index.
import fs from "fs";
import path from "path";
import { Case, JOBS, runModel } from "./jobs";

const DATA_DIR = path.join(__dirname, "data");
const MODELS = (process.env.DISTILL_LABELLERS ?? "qwen3.8:27b,gemma4:12b").split(",");

export function labelFile(model: string) {
  return path.join(DATA_DIR, `labels-${model.replace(/[:/]/g, "_")}.jsonl`);
}

export function readInputs(): Case[] {
  return fs.readFileSync(path.join(DATA_DIR, "inputs.jsonl"), "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l));
}

async function main() {
  const inputs = readInputs();
  for (const model of MODELS) {
    const file = labelFile(model);
    const done = new Set<number>();
    if (fs.existsSync(file)) for (const l of fs.readFileSync(file, "utf8").split("\n").filter(Boolean)) done.add(JSON.parse(l).i);
    const out = fs.createWriteStream(file, { flags: "a" });
    const started = Date.now();
    let n = 0, errors = 0, consecutiveErrors = 0;
    console.log(`\n${model}: ${done.size} already labelled, ${inputs.length - done.size} to go`);

    for (let i = 0; i < inputs.length; i++) {
      if (done.has(i)) continue;
      const c = inputs[i];
      const spec = JOBS[c.job];
      try {
        const r = await runModel(model, spec.prompt(c), spec.numPredict, spec.temperature, false, 180000);
        out.write(JSON.stringify({ i, raw: r.text }) + "\n");
        consecutiveErrors = 0;
      } catch (err: any) {
        errors++; consecutiveErrors++;
        console.warn(`\n  #${i} failed: ${err.message.slice(0, 150)}`);
        if (consecutiveErrors >= 10) throw new Error(`${model}: 10 failures in a row — stopping (rerun to resume)`);
      }
      n++;
      if (n % 25 === 0) {
        const rate = (Date.now() - started) / n;
        const left = inputs.length - done.size - n;
        process.stdout.write(`\r  ${done.size + n}/${inputs.length}  (${(rate / 1000).toFixed(1)} s each, ~${Math.round(left * rate / 60000)} min left, ${errors} errors)   `);
      }
    }
    await new Promise(res => out.end(res));
    await fetch(process.env.OLLAMA_URL ?? "http://localhost:11434/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model, keep_alive: 0 }) }).catch(() => {});
    console.log(`\n${model}: finished (${errors} errors)`);
  }
}

if (require.main === module) main().catch(err => { console.error(err); process.exit(1); });
