// Offline checks for the "what I did" record and the outside-host log (no model, no network).
//   npx tsx scripts/tracecheck.ts
import * as fs from "fs";
import * as path from "path";
import {
  newTrace, addStep, summarize, traceFields, stepForFetch, isLoopbackHost, noteOutsideHost, outsideHostLog,
  resetOutsideHostLog, traceMiddleware, currentTrace, setTraceIntent, withPurpose, noteModelCall, tracePhase, MAX_STEPS,
} from "../trace";

let failed = 0;
function check(name: string, ok: boolean, detail = ""): void {
  if (!ok) { failed++; console.error(`FAIL ${name}${detail ? `: ${detail}` : ""}`); }
}

// --- which calls become steps ---
const t = newTrace(1000);
const ollama = (body: object) => stepForFetch(t, new URL("http://127.0.0.1:11434/api/generate"), JSON.stringify(body), 250);
const plain = ollama({ model: "noah:4b", prompt: "x", stream: false });
check("a plain model call is a model step", plain?.kind === "model" && plain.detail === "noah:4b" && plain.ms === 250, JSON.stringify(plain));
check("a streamed model call is left to note itself", ollama({ model: "noah:4b", stream: true }) === null);
const seeing = ollama({ model: "qwen3.5:9b", images: ["abc"], stream: false });
check("a model call with a picture says so", !!seeing && /looking at a picture/.test(seeing.detail ?? ""), JSON.stringify(seeing));
check("unreadable body still counts as a model call", stepForFetch(t, new URL("http://localhost:11434/api/generate"), undefined, 5)?.kind === "model");
check("web search is named", stepForFetch(t, new URL("http://127.0.0.1:8888/search?q=secret"), undefined, 90)?.label === "web search (local SearXNG)");
check("speech service is named", stepForFetch(t, new URL("http://127.0.0.1:5001/speak"), undefined, 5)?.label === "speech service");
check("unknown local ports are not shown", stepForFetch(t, new URL("http://127.0.0.1:3000/api/x"), undefined, 5) === null);
const outside = stepForFetch(t, new URL("https://api.open-meteo.com/v1/forecast?latitude=54.6&longitude=-5.9"), undefined, 120);
check("an outside call shows only the host", outside?.kind === "web" && outside.label === "api.open-meteo.com" && !JSON.stringify(outside).includes("latitude"), JSON.stringify(outside));
check("loopback names", isLoopbackHost("localhost") && isLoopbackHost("127.0.0.1") && isLoopbackHost("[::1]") && !isLoopbackHost("example.com") && !isLoopbackHost("127.evil.com"));

// --- the list of steps ---
const m = newTrace(0);
addStep(m, { kind: "web", label: "api.open-meteo.com", ms: 100 });
addStep(m, { kind: "web", label: "api.open-meteo.com", ms: 50 });
addStep(m, { kind: "web", label: "api.open-meteo.com", ms: 25 });
check("the same call straight after itself is one line", m.steps.length === 1 && m.steps[0].ms === 175 && /x3/.test(m.steps[0].detail ?? ""), JSON.stringify(m.steps));
const full = newTrace(0);
for (let i = 0; i < MAX_STEPS + 10; i++) addStep(full, { kind: "tool", label: `tool ${i}`, ms: 1 });
check("the list stops growing", full.steps.length === MAX_STEPS);

// --- summary ---
const s = newTrace(10_000);
s.intent = "WEATHER";
addStep(s, { kind: "model", label: "deciding what you meant", detail: "noah:4b", ms: 300 });
const sum = summarize(s, 12_500);
check("total time is start to finish", sum.totalMs === 2500);
check("intent is put in words", /weather/.test(sum.understood), sum.understood);
check("no label says so", /keywords/.test(summarize(newTrace(0), 5).understood));
check("a summary does not change the trace", s.steps.length === 1 && s.phase === null);
check("traceFields is empty without a trace", Object.keys(traceFields(undefined)).length === 0);

// --- phases of a long job ---
const p = newTrace(0);
p.phase = { label: "building the 3D shape", since: 1000 };
const pSum = summarize(p, 61_000);
check("the running phase is closed in the summary", pSum.steps.length === 1 && pSum.steps[0].kind === "phase" && pSum.steps[0].ms === 60_000, JSON.stringify(pSum.steps));
check("closing it in the summary leaves the trace open", p.phase !== null && p.steps.length === 0);

// --- inside a request ---
async function inRequest(): Promise<void> {
  await new Promise<void>((resolve) => {
    traceMiddleware(null, null, () => {
      (async () => {
        const tr = currentTrace()!;
        check("a request has its own trace", !!tr && tr.steps.length === 0);
        setTraceIntent("SEARCH");
        await withPurpose("deciding what you meant", async () => {
          await new Promise(r => setTimeout(r, 5));
          noteModelCall("noah:4b", 40);
        });
        noteModelCall("noah:4b", 900, false, "writing the answer");
        tracePhase("one");
        tracePhase("two");
        const sm = summarize(tr);
        check("purpose labels the call made inside it", sm.steps[0]?.label === "deciding what you meant", JSON.stringify(sm.steps));
        check("an explicit purpose wins", sm.steps[1]?.label === "writing the answer");
        check("phases are listed in order", sm.steps.some(x => x.label === "one") && sm.steps[sm.steps.length - 1].label === "two");
        check("the purpose is dropped afterwards", tr.purpose === null);
        check("intent is kept", tr.intent === "SEARCH");
        resolve();
      })();
    });
  });
  // two requests at once don't see each other's trace
  const seen: string[] = [];
  await Promise.all(["A", "B"].map(name => new Promise<void>(resolve => {
    traceMiddleware(null, null, () => {
      (async () => {
        setTraceIntent(name);
        await new Promise(r => setTimeout(r, name === "A" ? 20 : 5));
        seen.push(`${name}:${currentTrace()!.intent}`);
        resolve();
      })();
    });
  })));
  check("requests don't share a trace", seen.sort().join() === "A:A,B:B", seen.join());
  check("outside a request there is no trace", currentTrace() === undefined);
}

// --- the outside-host log keeps hosts and counts only ---
resetOutsideHostLog();
noteOutsideHost("API.Open-Meteo.com", 1);
noteOutsideHost("api.open-meteo.com", 5);
noteOutsideHost("example.org", 3);
const log = outsideHostLog();
check("hosts are counted case-insensitively", log.find(x => x.host === "api.open-meteo.com")?.count === 2, JSON.stringify(log));
check("most recent first", log[0].host === "api.open-meteo.com");
check("the log holds only host, count and times", Object.keys(log[0]).sort().join() === "count,firstAt,host,lastAt");

// --- the server uses it ---
const server = fs.readFileSync(path.join(__dirname, "..", "server.ts"), "utf8");
check("the chat route runs inside a trace", server.indexOf("app.use('/api/chat', traceMiddleware)") !== -1 && server.indexOf("app.use('/api/chat', traceMiddleware)") < server.indexOf("app.post('/api/chat'"));
check("the fetch recorder is installed before routes", server.indexOf("installFetchRecorder();") !== -1 && server.indexOf("installFetchRecorder();") < server.indexOf("app.use(express.json"));
check("the streamed answer carries the trace", /traceFields\(requestTrace\)\), type: "done"/.test(server));
check("plain answers carry the trace", /\.\.\.traceFields\(requestTrace\) \}\) as typeof res\.json/.test(server) || /traceFields\(requestTrace\) \}\)\)/.test(server));

inRequest().then(() => {
  if (failed > 0) { console.error(`${failed} trace check(s) failed`); process.exit(1); }
  console.log("all trace checks passed");
});
