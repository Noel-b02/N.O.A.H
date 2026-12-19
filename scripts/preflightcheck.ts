// Offline checks for preflight.ts: every check with a pretend probe, and the wording of the
// startup message and the log. Needs nothing running.
//
//   npx tsx scripts/preflightcheck.ts
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { runPreflight, startupNotice, startupResults, speechStillLoading, summaryLine, formatList, logText, appendLog, problemsOf, Check, Probe, PreflightConfig, PRIVATE_PATHS } from "../preflight";

let failed = 0;
const eq = (name: string, got: unknown, want: unknown) => {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) { failed++; console.log(`FAIL ${name}\n  got:  ${a}\n  want: ${b}`); }
};

const cfg: PreflightConfig = {
  baseUrl: "http://noah", ollamaBase: "http://ollama", searxngUrl: "http://search", speechUrl: "http://speech", visionUrl: "http://vision",
  speechExpected: true, visionExpected: false, chatModel: "noah:4b", codeModel: "qwen3.5:9b",
  publicDir: "/pub", dataDirs: ["/mem", "/logs"], historyFile: "/mem/active.json",
};
const PAGE = "<!DOCTYPE html>\r\n<html>noah page</html>";
const ok = (text = "ok") => ({ status: 200, text });

// A healthy world; each test spoils one thing.
function world(over: { urls?: Record<string, { status: number; text: string } | null>; files?: Record<string, string | null>; unwritable?: string[] } = {}): Probe {
  const urls: Record<string, { status: number; text: string } | null> = {
    "http://noah/api/job-status": ok("{}"), "http://noah/": ok(PAGE.replace(/\r\n/g, "\n")),
    "http://ollama/api/version": ok("{}"),
    "http://ollama/api/tags": ok(JSON.stringify({ models: [{ name: "noah:4b" }, { name: "qwen3.5:9b" }] })),
    "http://ollama/api/ps": ok(JSON.stringify({ models: [{ name: "noah:4b" }] })),
    "http://search/healthz": ok(), "http://speech/health": ok(), "http://vision/health": null,
    ...over.urls,
  };
  const files: Record<string, string | null> = { [path.join("/pub", "index.html")]: PAGE, "/mem/active.json": "[]", ...over.files };
  return {
    async get(url) { return url in urls ? urls[url] : { status: 404, text: "Cannot GET" }; },
    readText(f) { return f in files ? files[f] : null; },
    writable(d) { return !(over.unwritable ?? []).includes(d); },
  };
}
const by = (rs: Check[], id: string) => rs.find(r => r.id === id)!;

(async () => {
  const healthy = await runPreflight(cfg, world());
  eq("healthy: nothing wrong", problemsOf(healthy).length, 0);
  eq("healthy: camera off on purpose is skipped", by(healthy, "vision").status, "skip");
  eq("healthy: no startup message", startupNotice(healthy), null);
  eq("healthy: summary", summaryLine(healthy), "10 passed, 0 failed, 0 warnings, 1 skipped");

  const noSearch = await runPreflight(cfg, world({ urls: { "http://search/healthz": null } }));
  eq("search down", [by(noSearch, "search").status, problemsOf(noSearch).length], ["fail", 1]);
  eq("search down: message", startupNotice(noSearch), "Startup check: web search isn't responding, so I can't look things up or write research reports. The search container may not be running (is Docker open?).");

  const noSpeech = await runPreflight(cfg, world({ urls: { "http://speech/health": null } }));
  eq("speech down but expected", by(noSpeech, "speech").status, "fail");
  const speechOff = await runPreflight({ ...cfg, speechExpected: false }, world({ urls: { "http://speech/health": null } }));
  eq("speech down but switched off: not a problem", [by(speechOff, "speech").status, problemsOf(speechOff).length], ["skip", 0]);
  const speechOffButUp = await runPreflight({ ...cfg, speechExpected: false }, world());
  eq("speech up though not expected: fine", by(speechOffButUp, "speech").status, "pass");

  const cameraWanted = await runPreflight({ ...cfg, visionExpected: true }, world());
  eq("camera wanted but not answering", by(cameraWanted, "vision").status, "fail");

  const noOllama = await runPreflight(cfg, world({ urls: { "http://ollama/api/version": null } }));
  eq("ollama down: the dependent checks are skipped, not failed", [by(noOllama, "ollama").status, by(noOllama, "models").status, by(noOllama, "loaded").status], ["fail", "skip", "skip"]);

  const noChat = await runPreflight(cfg, world({ urls: { "http://ollama/api/tags": ok(JSON.stringify({ models: [{ name: "qwen3.5:9b" }] })) } }));
  eq("chat model missing", [by(noChat, "models").status, by(noChat, "models").problem], ["fail", "my chat model noah:4b isn't installed"]);
  const noCode = await runPreflight(cfg, world({ urls: { "http://ollama/api/tags": ok(JSON.stringify({ models: [{ name: "noah:4b" }] })) } }));
  eq("code model missing is a warning", by(noCode, "models").status, "warn");
  const latest = await runPreflight({ ...cfg, chatModel: "gemma", codeModel: "llama3" }, world({ urls: { "http://ollama/api/tags": ok(JSON.stringify({ models: [{ name: "gemma:latest" }, { name: "llama3:8b" }] })) } }));
  eq("model names match with :latest and tags", by(latest, "models").status, "pass");

  const cold = await runPreflight(cfg, world({ urls: { "http://ollama/api/ps": ok(JSON.stringify({ models: [] })) } }));
  eq("chat model not loaded: warning, slow first reply", [by(cold, "loaded").status, startupNotice(cold)], ["warn", "Startup check: noah:4b isn't loaded yet, so my first reply will be slow (several seconds)."]);

  const stale = await runPreflight(cfg, world({ urls: { "http://noah/": ok("<html>old page</html>") } }));
  eq("stale page served", by(stale, "page").status, "warn");
  const crlfPage = await runPreflight(cfg, world({ urls: { "http://noah/": ok(PAGE) } }));
  eq("line endings don't count as different", by(crlfPage, "page").status, "pass");

  const serverDown = await runPreflight(cfg, world({ urls: { "http://noah/api/job-status": null } }));
  eq("server down: stops there for the server checks", [by(serverDown, "server").status, serverDown.some(r => r.id === "page")], ["fail", false]);

  const leak = await runPreflight(cfg, world({ urls: { "http://noah/.env": ok("TELEGRAM_BOT_TOKEN=123") } }));
  eq("a readable .env is a failure", [by(leak, "private").status, by(leak, "private").detail], ["fail", "readable from the browser: /.env"]);
  const catchAll = Object.fromEntries(PRIVATE_PATHS.map(f => ["http://noah" + f, ok("<!DOCTYPE html><html>page</html>")]));
  eq("a catch-all that returns the page is not a leak", by(await runPreflight(cfg, world({ urls: catchAll })), "private").status, "pass");

  const locked = await runPreflight(cfg, world({ unwritable: ["/logs"] }));
  eq("unwritable data folder", [by(locked, "writable").status, by(locked, "writable").detail], ["fail", "can't write to: /logs"]);
  const broken = await runPreflight(cfg, world({ files: { "/mem/active.json": "[{oops" } }));
  eq("damaged conversation file is a warning", by(broken, "history").status, "warn");
  const fresh = await runPreflight(cfg, world({ files: { "/mem/active.json": null } }));
  eq("no conversation file yet is fine", by(fresh, "history").status, "pass");

  // several problems at once: failures first, one message
  const many = await runPreflight(cfg, world({ urls: { "http://search/healthz": null, "http://speech/health": null, "http://ollama/api/ps": ok(JSON.stringify({ models: [] })) } }));
  eq("several problems: failures come first", problemsOf(many).map(r => r.id), ["search", "speech", "loaded"]);
  eq("several problems: one message", startupNotice(many), "Startup check found 3 problems: web search isn't responding (I can't look things up or write research reports); the speech service isn't running (there's no voice in or out); noah:4b isn't loaded yet (my first reply will be slow (several seconds)). Details are in logs/preflight.log.");

  // the terminal list and the log
  const list = formatList(many);
  eq("list: marks", [list.includes("✔ Noah's server"), list.includes("✘ Web search"), list.includes("! Chat model loaded")], [true, true, true]);
  const when = new Date("2026-12-19T10:00:00Z");
  eq("log: a clean run is one line", logText(healthy, when, "startup"), "2026-12-19T10:00:00.000Z [startup] 10 passed, 0 failed, 0 warnings, 1 skipped\n");
  eq("log: problems get a line each", logText(noSearch, when, "manual"), "2026-12-19T10:00:00.000Z [manual] 9 passed, 1 failed, 0 warnings, 1 skipped\n  FAIL Web search: no answer from http://search -> I can't look things up or write research reports\n");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "noah-pf-"));
  const file = path.join(dir, "logs", "preflight.log");
  appendLog(file, "one\n"); appendLog(file, "two\n");
  eq("log: appends", fs.readFileSync(file, "utf8"), "one\ntwo\n");
  fs.writeFileSync(file, "x".repeat(250_000)); appendLog(file, "new\n");
  eq("log: a big log is rotated, not grown forever", [fs.readFileSync(file, "utf8"), fs.existsSync(file + ".old")], ["new\n", true]);
  fs.rmSync(dir, { recursive: true, force: true });

  // Startup: speech missing at first is probably still loading, so check again before warning
  const waits: number[] = [];
  const wait = async (ms: number) => { waits.push(ms); };
  const ran: string[] = [];
  const sequence = (...answers: Check[][]) => async (source: string) => { ran.push(source); return answers[Math.min(ran.length, answers.length) - 1]; };
  eq("speech missing: noticed as loading", [speechStillLoading(noSpeech), speechStillLoading(healthy), speechStillLoading(noSearch)], [true, false, false]);
  const loaded = await startupResults(sequence(noSpeech, healthy), wait, 5);
  eq("speech late: rechecked once, no warning", [ran, waits, startupNotice(loaded)], [["startup", "startup recheck"], [5], null]);
  ran.length = 0; waits.length = 0;
  const stillDown = await startupResults(sequence(noSpeech, noSpeech), wait, 5);
  eq("speech still down after the recheck: warned", [ran, startupNotice(stillDown)?.startsWith("Startup check: the speech service isn't running")], [["startup", "startup recheck"], true]);
  ran.length = 0; waits.length = 0;
  const fine = await startupResults(sequence(healthy), wait, 5);
  eq("healthy: no recheck, no waiting", [ran, waits, startupNotice(fine)], [["startup"], [], null]);
  ran.length = 0; waits.length = 0;
  const searchOnly = await startupResults(sequence(noSearch), wait, 5);
  eq("another problem: reported straight away", [ran, waits, startupNotice(searchOnly) !== null], [["startup"], [], true]);

  console.log(failed ? `${failed} preflight check(s) failed` : "all preflight checks passed");
  process.exit(failed ? 1 : 0);
})();
