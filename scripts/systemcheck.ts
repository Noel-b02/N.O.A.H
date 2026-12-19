// Offline checks for the PC controls (a pretend helper stands in for PowerShell: nothing on this PC changes).
//   npx tsx scripts/systemcheck.ts
import * as fs from "fs";
import * as path from "path";
import { parseSystemCommand, needsConfirm, confirmQuestion, runSystemCommand, ScriptRunner, ScriptResult } from "../systemControls";

let failed = 0;
function check(name: string, ok: boolean, detail = ""): void {
  if (!ok) { failed++; console.error(`FAIL ${name}${detail ? `: ${detail}` : ""}`); }
}
const P = (m: string) => JSON.stringify(parseSystemCommand(m));

// --- what counts as an order ---
const yes: [string, string][] = [
  ["turn the volume up", '{"kind":"volume","op":"up"}'],
  ["Turn the volume down by 20", '{"kind":"volume","op":"down","amount":20}'],
  ["set the volume to 30", '{"kind":"volume","op":"set","amount":30}'],
  ["set volume to 30%", '{"kind":"volume","op":"set","amount":30}'],
  ["volume to half", '{"kind":"volume","op":"set","amount":50}'],
  ["put the volume at 80 percent", '{"kind":"volume","op":"set","amount":80}'],
  ["hey Noah, volume up", '{"kind":"volume","op":"up"}'],
  ["make it louder", '{"kind":"volume","op":"up"}'],
  ["quieter please", '{"kind":"volume","op":"down"}'],
  ["what's the volume?", '{"kind":"volume","op":"get"}'],
  ["mute the sound", '{"kind":"mute","op":"mute"}'],
  ["unmute the pc", '{"kind":"mute","op":"unmute"}'],
  ["brightness to 40", '{"kind":"brightness","op":"set","amount":40}'],
  ["set the screen brightness to 40%", '{"kind":"brightness","op":"set","amount":40}'],
  ["make the screen brighter", '{"kind":"brightness","op":"up"}'],
  ["dim the screen", '{"kind":"brightness","op":"down"}'],
  ["brightness down by 15", '{"kind":"brightness","op":"down","amount":15}'],
  ["what's the brightness?", '{"kind":"brightness","op":"get"}'],
  ["lock my pc", '{"kind":"lock"}'],
  ["can you lock the computer", '{"kind":"lock"}'],
  ["lock the screen", '{"kind":"lock"}'],
  ["put the pc to sleep", '{"kind":"sleep"}'],
  ["put my computer to sleep please", '{"kind":"sleep"}'],
  ["sleep the pc", '{"kind":"sleep"}'],
  ["set the volume to 500", '{"kind":"volume","op":"set","amount":100}'],
];
for (const [m, want] of yes) check(`order: ${m}`, P(m) === want, `got ${P(m)}`);

const no = [
  "how do I lock my pc?", "why is the volume so low", "the volume was too loud at the gig yesterday",
  "I love this song, turn it up", "go to sleep", "I need to lock in and study", "my screen is cracked",
  "what's the weather like?", "write a function to set the volume to 50", "mute yourself", "mute", "mute the replies",
  "talk faster please", "turn the camera off", "use my headset mic", "shut down the pc", "restart the computer", "",
];
for (const m of no) check(`not an order: ${m || "(empty)"}`, P(m) === "null", `got ${P(m)}`);

// --- lock and sleep ask first; shut down and restart don't exist ---
check("lock asks first", needsConfirm({ kind: "lock" }) && /yes to confirm/.test(confirmQuestion({ kind: "lock" })));
check("sleep asks first and warns", needsConfirm({ kind: "sleep" }) && /offline/.test(confirmQuestion({ kind: "sleep" })));
check("volume doesn't ask", !needsConfirm({ kind: "volume", op: "up" }) && !needsConfirm({ kind: "brightness", op: "down" }) && !needsConfirm({ kind: "mute", op: "mute" }));
const source = fs.readFileSync(path.join(__dirname, "..", "systemControls.ts"), "utf8");
const ps = fs.readFileSync(path.join(__dirname, "..", "system", "sysctl.ps1"), "utf8");
check("no shut down or restart anywhere", !/shutdown|restart-computer|stop-computer|InitiateSystemShutdown/i.test(source + ps));
const server = fs.readFileSync(path.join(__dirname, "..", "server.ts"), "utf8");
check("the server asks before lock or sleep", /needsConfirm\(systemCommand\)/.test(server) && /pendingSystemConfirm/.test(server));

// --- doing it, with a pretend PC ---
function pc(state: { volume: number; muted: boolean; brightness: number | null }, calls: string[] = []): ScriptRunner {
  return async (action, value): Promise<ScriptResult> => {
    calls.push(value === undefined ? action : `${action} ${value}`);
    switch (action) {
      case "volume-get": return { ok: true, volume: state.volume, muted: state.muted };
      case "volume-set": state.volume = Number(value); return { ok: true, volume: state.volume, muted: state.muted };
      case "mute-set": state.muted = value === "1"; return { ok: true, volume: state.volume, muted: state.muted };
      case "brightness-get": return state.brightness === null ? { ok: false, error: "this screen doesn't let software change its brightness" } : { ok: true, brightness: state.brightness };
      case "brightness-set": state.brightness = Number(value); return { ok: true, brightness: state.brightness };
      default: return { ok: true };
    }
  };
}
(async () => {
  const calls: string[] = [];
  const state = { volume: 66, muted: false, brightness: 75 as number | null };
  const run = pc(state, calls);
  check("up goes ten", (await runSystemCommand({ kind: "volume", op: "up" }, run)) === "Volume up to 76%." && state.volume === 76);
  check("down by an amount", (await runSystemCommand({ kind: "volume", op: "down", amount: 30 }, run)) === "Volume down to 46%." && state.volume === 46);
  check("set", (await runSystemCommand({ kind: "volume", op: "set", amount: 30 }, run)) === "Volume set to 30%." && state.volume === 30);
  state.volume = 5;
  check("never below zero", (await runSystemCommand({ kind: "volume", op: "down", amount: 50 }, run)) === "Volume down to 0%." && state.volume === 0);
  state.volume = 95;
  check("never above 100", (await runSystemCommand({ kind: "volume", op: "up" }, run)) === "Volume up to 100%." && state.volume === 100);
  check("get says the level", (await runSystemCommand({ kind: "volume", op: "get" }, run)) === "The volume is at 100%.");
  check("mute", (await runSystemCommand({ kind: "mute", op: "mute" }, run)) === "Muted." && state.muted);
  check("a muted PC is mentioned", /still muted/.test(await runSystemCommand({ kind: "volume", op: "up" }, run)));
  check("unmute says the level", /^Unmuted\. The volume is at \d+%\.$/.test(await runSystemCommand({ kind: "mute", op: "unmute" }, run)) && !state.muted);
  check("brightness up", (await runSystemCommand({ kind: "brightness", op: "up" }, run)) === "Brightness up to 85%." && state.brightness === 85);
  state.brightness = null;
  check("a screen that can't change says so", /couldn't change the brightness: this screen doesn't let software/.test(await runSystemCommand({ kind: "brightness", op: "up" }, run)));
  const before = calls.length;
  check("lock only runs when told to", (await runSystemCommand({ kind: "lock" }, run)) === "Locking the PC." && calls[calls.length - 1] === "lock" && calls.length === before + 1);
  check("a failing helper is explained", /couldn't lock the PC: helper broke/.test(await runSystemCommand({ kind: "lock" }, async () => ({ ok: false, error: "helper broke" }))));

  if (failed > 0) { console.error(`${failed} system control check(s) failed`); process.exit(1); }
  console.log("all system control checks passed");
})();
