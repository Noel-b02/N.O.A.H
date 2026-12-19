// Checks on the "tools are busy" signal behind the orb's working colour.
// No Noah needed:
//   npx tsx scripts/activitycheck.ts
import { whileBusy, toolsBusy, resetActivity, BUSY_LINGER_MS } from "../activity";

let failed = 0;
function eq(name: string, got: unknown, want: unknown) {
  if (JSON.stringify(got) !== JSON.stringify(want)) { failed++; console.log(`FAIL  ${name}\n   want: ${JSON.stringify(want)}\n   got:  ${JSON.stringify(got)}`); }
}

async function main() {
  resetActivity();
  eq("idle at the start", toolsBusy(), false);

  // busy while the work runs, and the answer comes back
  let release: () => void = () => {};
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const job = whileBusy(async () => { await gate; return 42; });
  eq("busy while running", toolsBusy(), true);
  release();
  eq("the work's answer is returned", await job, 42);

  // lingers, then goes quiet (checked against a later clock, no waiting)
  eq("still busy just after", toolsBusy(), true);
  eq("quiet after the linger", toolsBusy(Date.now() + BUSY_LINGER_MS + 50), false);

  // two at once: busy until both are done
  resetActivity();
  let r1: () => void = () => {}, r2: () => void = () => {};
  const a = whileBusy(() => new Promise<void>((resolve) => { r1 = resolve; }));
  const b = whileBusy(() => new Promise<void>((resolve) => { r2 = resolve; }));
  r1(); await a;
  eq("busy while one is left", toolsBusy(Date.now() + BUSY_LINGER_MS + 50), true);
  r2(); await b;
  eq("quiet when both are done", toolsBusy(Date.now() + BUSY_LINGER_MS + 50), false);

  // work that throws still clears the count
  resetActivity();
  let threw = false;
  try { await whileBusy(async () => { throw new Error("boom"); }); } catch { threw = true; }
  eq("the error still reaches the caller", threw, true);
  eq("a failure does not leave it stuck busy", toolsBusy(Date.now() + BUSY_LINGER_MS + 50), false);

  if (failed) { console.log(`${failed} activity check(s) failed`); process.exit(1); }
  console.log("all activity checks passed");
}
main();
