// Offline tests for the wake word "Noah": the voice-activity gate and the name finder (public/wakeword.js, the
// same file the page loads), plus static checks that the feature stays off by default and never saves audio.
import * as fs from "fs";
import * as path from "path";

let failures = 0;
const check = (name: string, ok: boolean, detail = "") => { if (!ok) { failures++; console.log(`FAIL ${name} ${detail}`); } };

const root = path.join(__dirname, "..");
const sandbox: any = {};
new Function("window", fs.readFileSync(path.join(root, "public", "wakeword.js"), "utf8"))(sandbox);
const { createGate, findWake } = sandbox.noahWake as { createGate: (o?: any) => any; findWake: (t: string) => { heard: boolean; command: string } };

// ---- the name ----
const yes: [string, string][] = [
  ["Noah", ""], ["Noah.", ""], ["Hey Noah", ""], ["hey, Noah!", ""], ["Okay Noah", ""], ["OK, NOAA, turn the volume down a bit please.", "turn the volume down a bit please."],
  ["Noah, what's the weather like today?", "what's the weather like today?"], ["Noah what's the weather", "what's the weather"],
  ["Hey Noah what time is it", "what time is it"], ["What's the time Noah?", "What's the time"], ["what's the time, Noah?", "what's the time"],
  ["No ah, lights on", "lights on"], ["noa stop", "stop"], ["Hi Noah.", ""], ["NOAH", ""],
];
for (const [text, command] of yes) {
  const r = findWake(text);
  check(`wakes on "${text}"`, r.heard && r.command === command, JSON.stringify(r));
}
const no = [
  "", "   ", "What is the capital of France?", "I told Noah about it yesterday.", "I told Noor about it yesterday.", "Noah's ark was big", "Nora, what's for tea",
  "Nova is a nice name", "we were talking about Noah and what he did with the animals on the boat for forty days", "know about it", "no, I said yes",
  "Thank you.", "the answer is no ah well", "Hello there",
];
for (const text of no) {
  const r = findWake(text);
  check(`does not wake on "${text}"`, !r.heard, JSON.stringify(r));
}

// ---- the gate: 85 ms slices, as the page feeds it ----
const SLICE = 85;
function run(levels: number[], options?: any) {
  const gate = createGate(options);
  const events: [number, string][] = [];
  levels.forEach((rms, i) => { const e = gate.feed(rms, i * SLICE); if (e) events.push([i, e]); });
  return events;
}
const quiet = (n: number, level = 0.004) => Array(n).fill(level);
const loud = (n: number, level = 0.08) => Array(n).fill(level);

check("silence makes no events", run(quiet(200)).length === 0);
check("a spoken sentence starts then ends", JSON.stringify(run([...quiet(40), ...loud(20), ...quiet(20)]).map(e => e[1])) === JSON.stringify(["start", "end"]));
const sentence = run([...quiet(40), ...loud(20), ...quiet(20)]);
check("it starts within two slices of the first loud one", sentence[0][0] === 41, JSON.stringify(sentence));
check("it ends about 700 ms after the last loud slice", sentence[1][0] >= 60 + 8 && sentence[1][0] <= 60 + 10, JSON.stringify(sentence));
check("a one-slice click is ignored", run([...quiet(40), ...loud(1), ...quiet(40)]).length === 0);
check("a short bump (two slices) is discarded, not sent", JSON.stringify(run([...quiet(40), ...loud(2), ...quiet(40)]).map(e => e[1])) === JSON.stringify(["start", "discard"]));
check("a pause inside a sentence does not split it", JSON.stringify(run([...quiet(40), ...loud(8), ...quiet(5), ...loud(8), ...quiet(20)]).map(e => e[1])) === JSON.stringify(["start", "end"]));
check("a long pause splits two sentences", JSON.stringify(run([...quiet(40), ...loud(8), ...quiet(15), ...loud(8), ...quiet(20)]).map(e => e[1])) === JSON.stringify(["start", "end", "start", "end"]));
const endless = run([...quiet(30), ...loud(300)]);
check("endless sound is cut off and sent after about nine seconds", endless.some(e => e[1] === "end") && endless[1][0] - endless[0][0] <= 9000 / SLICE + 2, JSON.stringify(endless.slice(0, 3)));
// pausing (Noah talking) and carrying on must not make the gate learn the next sentence as "the room"
{
  const gate = createGate();
  let t = 0; const events: string[] = [];
  const f = (rms: number) => { const e = gate.feed(rms, t); t += SLICE; if (e) events.push(e); };
  for (let i = 0; i < 40; i++) f(0.004);
  for (let i = 0; i < 20; i++) { gate.reset(); t += SLICE; }       // paused for about two seconds
  for (let i = 0; i < 6; i++) f(0.004);
  for (let i = 0; i < 12; i++) f(0.12);                            // spoken straight after
  for (let i = 0; i < 14; i++) f(0.004);
  check("speaking right after a pause is still heard", events.join() === "start,end", events.join());
}
// a noisy room (steady hum at 0.02) must not count as speech, but a voice above it must
check("steady room noise is not speech", run(quiet(200, 0.02)).length === 0 || run(quiet(200, 0.02)).every(e => e[0] < 12));
check("a voice over a hum is heard", run([...quiet(120, 0.02), ...loud(15, 0.2), ...quiet(20, 0.02)]).map(e => e[1]).join() === "start,end");
check("a very quiet whisper-level murmur is not speech", run(quiet(100, 0.008)).length === 0);

// ---- static checks: off by default, local only, nothing saved ----
const html = fs.readFileSync(path.join(root, "public", "index.html"), "utf8");
check("page loads wakeword.js", html.includes('src="/wakeword.js"'));
check("wake word is off unless switched on", /localStorage\.getItem\('noah\.wakeWord'\) === '1'/.test(html));
check("page checks audio with /api/wake", html.includes("/api/wake"));
const server = fs.readFileSync(path.join(root, "server.ts"), "utf8");
check("server has /api/wake", server.includes("app.post('/api/wake'"));
const wakeRoute = server.slice(server.indexOf("app.post('/api/wake'"), server.indexOf("app.post('/api/wake'") + 1400);
check("/api/wake touches no history, transcript or voice clip", !/conversationHistory|saveHistory|lastTranscript|lastVoiceClip/.test(wakeRoute));
const py = fs.readFileSync(path.join(root, "speech", "server.py"), "utf8");
const pyWake = py.slice(py.indexOf('@app.post("/wake")'), py.indexOf("class LearnRequest"));
check("speech /wake exists", pyWake.length > 100);
check("speech /wake learns no voice", !/_who_spoke|speaker_model|voiceprints/.test(pyWake));
check("speech /wake deletes the audio", pyWake.includes("os.remove(tmp_path)"));

if (failures) { console.log(`${failures} failure(s)`); process.exit(1); }
console.log("all wake word checks passed");
