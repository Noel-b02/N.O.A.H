// Prints the preflight checklist for the Noah that is running now (npm run preflight).
// It asks that Noah for the list, so it uses his real settings, and it only looks: no chat message
// is ever sent. Use PORT=3020 (or pass a port) to check a spare copy instead.
//
//   npm run preflight            Noah on port 3000
//   npm run preflight -- 3020    Noah on port 3020
import { formatList, Check } from "../preflight";

const port = process.argv[2] ?? process.env.PORT ?? "3000";

(async () => {
  let results: Check[];
  try {
    const res = await fetch(`http://127.0.0.1:${port}/api/preflight`, { signal: AbortSignal.timeout(30_000) });
    if (!res.ok) throw new Error(`answered ${res.status}`);
    results = (await res.json() as { results: Check[] }).results;
  } catch (err: any) {
    console.log(`✘ Noah's server        no answer on port ${port} (${err.message})\n\nStart Noah and run this again.`);
    process.exit(1);
  }
  console.log(formatList(results));
  process.exit(results.some(r => r.status === "fail") ? 1 : 0);
})();
