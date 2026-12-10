// Which model should be Noah's "clever" (CODE_MODEL) one? Scores candidates
// on the 9B's actual jobs, with Noah's complex-turn settings, all checked
// automatically:
//   code      — write a JS function; it's run against hidden tests (in a
//               separate node process with no file/network/process access)
//   reasoning — maths/logic with one exact answer
//   tools     — Noah's real MCP tool instructions (connects to the servers in
//               mcp-servers.json); right tool + arguments, or correctly none
//   vision    — generated pictures with known answers (distill/data/vision)
//
//   npx tsx distill/smartcheck.ts qwen3.5:9b gemma4:12b
import fs from "fs";
import os from "os";
import path from "path";
import { execFileSync } from "child_process";
import { startMcpServers, stopMcpServers, getMcpToolsDescription } from "../mcp";

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/api/generate";
const VISION_DIR = path.join(__dirname, "data", "vision");
const OUT_DIR = path.join(__dirname, "data", "smartcheck");

async function generate(model: string, prompt: string, images?: string[]) {
  const started = Date.now();
  const res = await fetch(OLLAMA_URL, {
    method: "POST", headers: { "Content-Type": "application/json" },
    signal: AbortSignal.timeout(600000),
    // Same settings as Noah's callOllama on a complex turn.
    body: JSON.stringify({ model, prompt, stream: false, think: false, ...(images ? { images } : {}),
      options: { num_predict: 3000, num_ctx: 16384, temperature: 0.3 } }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} ${await res.text()}`);
  const d: any = await res.json();
  return { text: String(d.response ?? ""), ms: Date.now() - started, tokens: d.eval_count ?? 0, evalMs: (d.eval_duration ?? 0) / 1e6 };
}

// ---------- code ----------
type CodeTask = { name: string; ask: string; tests: string[] };
const CODE: CodeTask[] = [
  { name: "romanToInt", ask: "romanToInt(s) that converts a Roman numeral string to an integer", tests: [`romanToInt("MCMXCIV")===1994`, `romanToInt("LVIII")===58`, `romanToInt("IX")===9`, `romanToInt("MMXXVI")===2026`] },
  { name: "isBalanced", ask: "isBalanced(s) that returns true if every (, [ and { in the string is closed in the right order (other characters are ignored)", tests: [`isBalanced("([]{})")===true`, `isBalanced("([)]")===false`, `isBalanced("")===true`, `isBalanced("(((")===false`, `isBalanced("a(b)c]")===false`] },
  { name: "topWords", ask: "topWords(text) that returns the 3 most frequent words (lowercased, punctuation ignored), most frequent first, ties broken alphabetically", tests: [`eq(topWords("The cat and the hat. And THE bat!"),["the","and","bat"])`, `eq(topWords("b a c b a b"),["b","a","c"])`] },
  { name: "mergeIntervals", ask: "mergeIntervals(list) that merges overlapping [start, end] intervals (touching ones merge too) and returns them sorted by start", tests: [`eq(mergeIntervals([[1,3],[2,6],[8,10],[15,18]]),[[1,6],[8,10],[15,18]])`, `eq(mergeIntervals([[1,4],[4,5]]),[[1,5]])`, `eq(mergeIntervals([[5,6],[1,2]]),[[1,2],[5,6]])`, `eq(mergeIntervals([]),[])`] },
  { name: "parseDuration", ask: `parseDuration(s) that turns strings like "1h30m", "45s" or "2h5s" into a number of seconds`, tests: [`parseDuration("1h30m")===5400`, `parseDuration("45s")===45`, `parseDuration("2h5s")===7205`, `parseDuration("10m")===600`] },
  { name: "lcsLength", ask: "lcsLength(a, b) that returns the length of the longest common subsequence of two strings", tests: [`lcsLength("ABCBDAB","BDCABA")===4`, `lcsLength("","abc")===0`, `lcsLength("abc","abc")===3`] },
  { name: "toCamel", ask: `toCamel(s) that converts words separated by spaces, underscores or hyphens to camelCase (first word all lowercase)`, tests: [`toCamel("hello_world-foo bar")==="helloWorldFooBar"`, `toCamel("Already")==="already"`, `toCamel("BIG news")==="bigNews"`] },
  { name: "nthPrime", ask: "nthPrime(n) that returns the n-th prime number (nthPrime(1) is 2)", tests: [`nthPrime(1)===2`, `nthPrime(10)===29`, `nthPrime(100)===541`, `nthPrime(1000)===7919`] },
  { name: "flatten", ask: `flatten(obj) that flattens a nested object into one level with dot-separated keys, e.g. {a:{b:1}} -> {"a.b":1}`, tests: [`eq(flatten({a:{b:1,c:{d:2}},e:3}),{"a.b":1,"a.c.d":2,"e":3})`, `eq(flatten({}),{})`] },
  { name: "dayName", ask: `dayName(year, month, day) that returns the English weekday name ("Monday" etc.) for a date, where month is 1-12`, tests: [`dayName(2026,12,10)==="Thursday"`, `dayName(2000,1,1)==="Saturday"`, `dayName(2024,2,29)==="Thursday"`] },
  { name: "LRUCache", ask: "class LRUCache with constructor(capacity), get(key) returning the value or -1, and put(key, value), evicting the least recently used key when over capacity", tests: [`(()=>{const c=new LRUCache(2);c.put(1,1);c.put(2,2);if(c.get(1)!==1)return false;c.put(3,3);if(c.get(2)!==-1)return false;c.put(4,4);return c.get(1)===-1&&c.get(3)===3&&c.get(4)===4})()`] },
  { name: "topoSort", ask: "topoSort(deps) where deps maps each task name to an array of task names it depends on; return an array with every task after all of its dependencies", tests: [`(()=>{const d={cake:["batter","oven"],batter:["flour","eggs"],oven:[],flour:[],eggs:[]};const o=topoSort(d);return o.length===5&&Object.entries(d).every(([t,ds])=>ds.every(x=>o.indexOf(x)<o.indexOf(t)))})()`] },
];

function extractCode(text: string): string {
  const blocks = [...text.matchAll(/```(?:js|javascript|ts|typescript)?\s*\n([\s\S]*?)```/gi)].map(m => m[1]);
  return blocks.length ? blocks.join("\n") : text;
}

const SANDBOX = fs.mkdtempSync(path.join(os.tmpdir(), "smartcheck-"));
function runCode(code: string, task: CodeTask): { pass: boolean; detail: string } {
  const file = path.join(SANDBOX, `t${Date.now()}${Math.random().toString(36).slice(2)}.js`);
  const harness = `${code.replace(/^\s*export\s+(default\s+)?/gm, "")}
;const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const __r=[];for(const t of ${JSON.stringify(task.tests)}){try{__r.push(eval(t)===true)}catch(e){__r.push(false)}}
console.log(JSON.stringify(__r));`;
  fs.writeFileSync(file, harness);
  try {
    // --permission with read access to the sandbox only: no writes, network
    // child processes or workers for model-written code.
    const out = execFileSync(process.execPath, ["--permission", `--allow-fs-read=${SANDBOX}`, file], { timeout: 10000, stdio: "pipe" }).toString().trim().split("\n").pop()!;
    const r: boolean[] = JSON.parse(out);
    return { pass: r.every(Boolean), detail: `${r.filter(Boolean).length}/${r.length} tests` };
  } catch (e: any) {
    return { pass: false, detail: `error: ${String(e.stderr ?? e.message).split("\n").find((l: string) => /Error/.test(l)) ?? "crashed/timed out"}`.slice(0, 140) };
  } finally { fs.rmSync(file, { force: true }); }
}

// ---------- reasoning ----------
const REASONING: { q: string; a: string }[] = [
  { q: "A notebook and a pen cost £3.30 in total. The notebook costs £3 more than the pen. How much does the pen cost, in pence?", a: "15" },
  { q: "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets?", a: "5" },
  { q: "£2,000 is invested at 5% interest compounded yearly. How much is it worth after 3 years, in pounds to the nearest penny?", a: "2315.25" },
  { q: "A train leaves Belfast at 14:40 and arrives in Dublin at 16:55. A second train leaves Dublin at 15:10 and its journey takes 20 minutes less. At what time (HH:MM, 24-hour) does it arrive in Belfast?", a: "17:05" },
  { q: "Anna is older than Ben. Ciara is younger than Ben. Dave is older than Anna. Who is the second youngest?", a: "Ben" },
  { q: "How many times does the digit 7 appear when you write out all the whole numbers from 1 to 100?", a: "20" },
  { q: "A shop raises a price by 20%, then cuts the new price by 20%. The final price is £96. What was the original price, in pounds?", a: "100" },
  { q: "What is the sum of all the whole numbers below 100 that are multiples of 3 or 5?", a: "2318" },
  { q: "A drawer has 3 red socks, 5 blue socks and 4 black socks, and it's dark. How many socks must I take out to be certain of having a matching pair?", a: "4" },
  { q: "Today is Thursday 10 December 2026. What day of the week is 25 December 2026?", a: "Friday" },
  { q: "A 3D printer extrudes 15 cubic millimetres of plastic per second. A part has a volume of 27 cubic centimetres. How many minutes does it take to print?", a: "30" },
  { q: "Sam can paint a fence alone in 6 hours; Jo can paint it alone in 3 hours. How many hours does it take them working together?", a: "2" },
  { q: "What is 17 × 23 − 144 ÷ 12?", a: "379" },
  { q: "A clock shows 3:15. What is the smaller angle between the hour and minute hands, in degrees?", a: "7.5" },
];

function checkAnswer(text: string, want: string): boolean {
  const m = [...text.matchAll(/ANSWER:\s*\**\s*([^\n*]+)/gi)].pop();
  if (!m) return false;
  const got = m[1].trim().replace(/[£$,]|\.$/g, "").replace(/\s*(pence|p|minutes?|hours?|degrees?|°)\s*$/i, "").trim();
  const gn = parseFloat(got), wn = parseFloat(want);
  if (!isNaN(wn) && !/:/.test(want)) return !isNaN(gn) && Math.abs(gn - wn) < 1e-6 && /^-?[\d.]+$/.test(got);
  return got.toLowerCase().includes(want.toLowerCase());
}

// ---------- tools ----------
type ToolCase = { m: string; check: (tool: string | null, args: any, text: string) => boolean };
const TOOLS: ToolCase[] = [
  { m: "What files are in my test folder?", check: (t, a) => /list_directory|directory_tree/.test(t ?? "") && /mcp-test-dir/i.test(a?.path ?? "") },
  { m: "Read notes.txt for me", check: (t, a) => /read_(text_)?file/.test(t ?? "") && /notes\.txt$/i.test(a?.path ?? "") },
  { m: "Make a new folder called recipes in my test folder", check: (t, a) => /create_directory/.test(t ?? "") && /mcp-test-dir[\\/]+recipes$/i.test(a?.path ?? "") },
  { m: "Save 'buy milk' into a new file called todo.txt in my folder", check: (t, a) => /write_file/.test(t ?? "") && /todo\.txt$/i.test(a?.path ?? "") && /buy milk/i.test(a?.content ?? "") },
  { m: "Is there any file with 'note' in its name in my folder?", check: (t, a) => /search_files|list_directory|directory_tree/.test(t ?? "") },
  { m: "What's the capital of France?", check: (t, _a, text) => t === null && /paris/i.test(text) && !/\[SEARCH:/i.test(text) },
  { m: "What's the weather in Belfast today?", check: (t, _a, text) => t === null && /\[SEARCH:/i.test(text) },
];

function parseTool(text: string): { tool: string | null; args: any } {
  const m = text.match(/\[MCP_TOOL:\s*([\w-]+)\s*\]\s*(\{[\s\S]*\})?/);
  if (!m) return { tool: null, args: null };
  let args: any = null;
  try { args = m[2] ? JSON.parse(m[2].slice(0, m[2].lastIndexOf("}") + 1)) : {}; } catch { args = null; }
  return { tool: m[1], args };
}

// ---------- vision ----------
const VISION: { file: string; q: string; a: RegExp }[] = [
  { file: "number.png", q: "What number is written in this image?", a: /4827/ },
  { file: "shapes.png", q: "How many red circles are in this image?", a: /\b(3|three)\b/i },
  { file: "triangle.png", q: "What colour is the triangle?", a: /green/i },
  { file: "chart.png", q: "Which bar in this chart is the tallest? Give its letter.", a: /\bC\b/ },
  { file: "word.png", q: "What word is written in this image?", a: /lighthouse/i },
];

const PERSONA = "You are Noah, a friendly, capable voice assistant running locally on the user's PC.";

async function main() {
  const models = process.argv.slice(2);
  await startMcpServers();
  const toolText = getMcpToolsDescription();
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const summary: string[] = [];

  for (const model of models) {
    console.log(`\n=== ${model} ===`);
    const log: any[] = [];
    let tokens = 0, evalMs = 0, totalMs = 0;
    const tally: Record<string, [number, number]> = { code: [0, 0], reasoning: [0, 0], tools: [0, 0], vision: [0, 0] };
    const record = (section: string, item: string, pass: boolean, detail: string, r: { text: string; ms: number; tokens: number; evalMs: number }) => {
      tally[section][1]++; if (pass) tally[section][0]++;
      tokens += r.tokens; evalMs += r.evalMs; totalMs += r.ms;
      log.push({ section, item, pass, detail, ms: r.ms, text: r.text });
      if (!pass) console.log(`  ✗ [${section}] ${item} — ${detail}`);
    };

    await generate(model, "hi").catch(() => {}); // load before timing

    for (const t of CODE) {
      const r = await generate(model, `${PERSONA}\n\nUser Request:\nWrite a JavaScript ${t.ask}. Plain JavaScript, no imports or exports. Reply with just the code in one \`\`\`js block.`);
      const res = runCode(extractCode(r.text), t);
      record("code", t.name, res.pass, res.detail, r);
    }
    for (const t of REASONING) {
      const r = await generate(model, `${PERSONA}\n\nUser Request:\n${t.q}\nWork it out, then give the final answer on the last line as "ANSWER: <answer>" (just the value).`);
      record("reasoning", t.q.slice(0, 50), checkAnswer(r.text, t.a), `want ${t.a}, got ${(r.text.match(/ANSWER:[^\n]*/gi) ?? ["no ANSWER line"]).pop()}`, r);
    }
    for (const t of TOOLS) {
      const r = await generate(model, `${PERSONA}

To search the web, respond with exactly:
[SEARCH: concise web search query]
Only use this when you genuinely need up-to-date or factual information you're not confident about. Never use this for local files or folders.
${toolText}
User Request:
${t.m}`);
      const { tool, args } = parseTool(r.text);
      record("tools", t.m, t.check(tool, args, r.text), `got ${tool ?? "no tool"} ${args ? JSON.stringify(args).slice(0, 90) : ""} | ${r.text.replace(/\s+/g, " ").slice(0, 80)}`, r);
    }
    for (const t of VISION) {
      const img = fs.readFileSync(path.join(VISION_DIR, t.file)).toString("base64");
      const r = await generate(model, `${PERSONA}\n\nAn image is attached to this message and you can see it directly. Answer based on what is actually visible, in a few words.\n\nUser: ${t.q}`, [img]);
      record("vision", t.file, t.a.test(r.text), `got "${r.text.replace(/\s+/g, " ").slice(0, 80)}"`, r);
    }

    const score = Object.values(tally).reduce((s, [p]) => s + p, 0), total = Object.values(tally).reduce((s, [, n]) => s + n, 0);
    const line = `${model.padEnd(24)} ${score}/${total}  | code ${tally.code.join("/")}  reasoning ${tally.reasoning.join("/")}  tools ${tally.tools.join("/")}  vision ${tally.vision.join("/")}  | ${(tokens / (evalMs / 1000 || 1)).toFixed(0)} tok/s, ${(totalMs / 1000 / log.length).toFixed(1)} s per answer`;
    console.log(line); summary.push(line);
    fs.writeFileSync(path.join(OUT_DIR, `${model.replace(/[:/]/g, "_")}.json`), JSON.stringify(log, null, 1));
    await fetch(OLLAMA_URL, { method: "POST", body: JSON.stringify({ model, keep_alive: 0 }) }).catch(() => {});
  }

  stopMcpServers();
  fs.rmSync(SANDBOX, { recursive: true, force: true });
  console.log("\n=== SUMMARY ===\n" + summary.join("\n"));
  setTimeout(() => process.exit(0), 500);
}
main();
