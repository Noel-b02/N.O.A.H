// Offline tests for the loading screen (public/bootscreen.js): when it stays, when it leaves, what it says.
import * as fs from "fs";
import * as path from "path";

let failures = 0;
const check = (name: string, ok: boolean, detail = "") => { if (!ok) { failures++; console.log(`FAIL ${name} ${detail}`); } };

const src = fs.readFileSync(path.join(__dirname, "..", "public", "bootscreen.js"), "utf8");
const win: any = {};                        // no document: only the deciding part loads
new Function("window", src)(win);
const { decide, MIN_MS, OPTIONAL_WAIT_MS, MAX_MS } = win.noahBoot;
const up = { ollama: true, searxng: true, speech: true };

check("stays before the server answers", !decide(3000, null).done);
check("everything up: still shown for a moment", !decide(MIN_MS - 1, up).done);
check("everything up: leaves", decide(MIN_MS, up).done);
const noSpeech = { ollama: true, searxng: true, speech: false };
check("waits a little for an optional service", !decide(MIN_MS, noSpeech).done && decide(MIN_MS, noSpeech).state.speech === "waiting");
const left = decide(OPTIONAL_WAIT_MS, noSpeech);
check("then leaves and calls it offline", left.done && left.state.speech === "offline" && left.state.ollama === "online");
const noModel = { ollama: false, searxng: true, speech: true };
check("holds longer without the chat model", !decide(OPTIONAL_WAIT_MS, noModel).done);
check("never longer than the limit", decide(MAX_MS, noModel).done && decide(MAX_MS, null).done);
check("progress only reaches the end when it leaves", decide(MAX_MS - 1, null).progress < 1 && decide(MAX_MS, null).progress === 1);

const html = fs.readFileSync(path.join(__dirname, "..", "public", "index.html"), "utf8");
check("page has the screen and loads its script after it", html.indexOf('id="boot-screen"') > 0 && html.indexOf('src="/bootscreen.js"') > html.indexOf('id="boot-screen"'));
for (const id of ["boot-core", "boot-ollama", "boot-searxng", "boot-speech", "boot-status", "boot-bar"]) check(`page has ${id}`, html.includes(id));
check("the status poll feeds it", html.includes("window.noahBoot.update(data.services)"));
check("it hides itself even if the script fails", /animation:\s*boot-failsafe/.test(html));
check("it makes no requests of its own", !/fetch\(|XMLHttpRequest/.test(src));

if (failures) { console.log(`${failures} failure(s)`); process.exit(1); }
console.log("all loading screen checks passed");
