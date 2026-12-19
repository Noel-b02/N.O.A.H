// Offline tests for the private-mode audit (netAudit.ts): no network, no PowerShell snapshot.
import * as fs from "fs";
import * as path from "path";
import { outsideAddresses, scanPage, whyHost, featureList, buildReport, guessRemote } from "../netAudit";
import { noteOutsideHost, resetOutsideHostLog } from "../trace";

let failures = 0;
const check = (name: string, ok: boolean, detail = "") => { if (!ok) { failures++; console.log(`FAIL ${name} ${detail}`); } };

// What counts as a load from outside
check("script src found", outsideAddresses(`<script src="https://cdn.example.com/a.js"></script>`).join() === "cdn.example.com");
check("stylesheet href found", outsideAddresses(`<link href='https://fonts.googleapis.com/css2?x=1' rel="stylesheet">`).join() === "fonts.googleapis.com");
check("css url() found", outsideAddresses(`a { background: url(https://img.example.org/x.png) }`).join() === "img.example.org");
check("fetch found", outsideAddresses("fetch('https://api.example.net/v1')").join() === "api.example.net");
check("module import found", outsideAddresses(`import x from "https://esm.example.com/x.js";`).join() === "esm.example.com");
check("xml namespace ignored", outsideAddresses(`<svg xmlns="http://www.w3.org/2000/svg"></svg>`).length === 0);
check("loopback ignored", outsideAddresses(`<script src="http://127.0.0.1:3000/a.js"></script><img src="http://localhost:3000/x.png">`).length === 0);
check("relative ignored", outsideAddresses(`<script src="/vendor/a.js"></script>`).length === 0);
check("plain text link in prose ignored", outsideAddresses(`<p>See https://example.com for more</p>`).length === 0);
check("same host once", outsideAddresses(`<script src="https://a.com/1.js"></script><script src="https://a.com/2.js"></script>`).length === 1);

// The real page must not load anything from outside: this is what "works offline" means.
const publicDir = path.join(__dirname, "..", "public");
const refs = scanPage(publicDir);
check("real page loads nothing from outside", refs.length === 0, JSON.stringify(refs));
for (const f of ["/vendor/tailwind/tailwindcss-cdn.js", "/vendor/model-viewer/model-viewer.min.js", "/vendor/fonts/fonts.css"]) {
  check(`index.html uses ${f}`, fs.readFileSync(path.join(publicDir, "index.html"), "utf8").includes(f));
  check(`${f} exists`, fs.existsSync(path.join(publicDir, f)));
}
const fontsCss = fs.readFileSync(path.join(publicDir, "vendor/fonts/fonts.css"), "utf8");
for (const m of fontsCss.matchAll(/url\((\/vendor\/fonts\/[^)]+)\)/g)) check(`font file ${m[1]} exists`, fs.existsSync(path.join(publicDir, m[1])));
check("fonts.css points nowhere outside", !/https?:\/\//.test(fontsCss.replace(/\/\*[\s\S]*?\*\//g, "")));

// Reasons given for hosts
check("weather reason", /weather/.test(whyHost("api.open-meteo.com")));
check("unknown host gets a general reason", /asked to read/.test(whyHost("some.site.example")));

// Telegram's address range is named; anything else is left as a bare address
check("telegram address named", guessRemote("149.154.166.110") === "Telegram");
check("other address not named", guessRemote("93.184.216.34") === undefined);
check("ipv6 not named", guessRemote("2001:db8::1") === undefined);

// Feature list follows the real settings
const none = featureList({}, "C:/nowhere", () => false);
check("telegram off without a token", !none.find(f => f.name === "Telegram bridge")!.on);
check("telegram on with a token", featureList({ TELEGRAM_BOT_TOKEN: "x" }, "C:/nowhere", () => false).find(f => f.name === "Telegram bridge")!.on);
check("song off without helper or key", !none.find(f => f.name === "What song is this?")!.on);

// The report carries host names and counts only
(async () => {
  resetOutsideHostLog();
  noteOutsideHost("API.Open-Meteo.com");
  noteOutsideHost("api.open-meteo.com");
  const report = await buildReport(path.join(__dirname, ".."), {}, false);
  check("report lists the contacted host once, counted twice", report.serverContacted.length === 1 && report.serverContacted[0].count === 2, JSON.stringify(report.serverContacted));
  check("report keys are only host/count/times/why", Object.keys(report.serverContacted[0]).sort().join() === "count,firstAt,host,lastAt,why");
  check("snapshot skipped when asked", report.connections === null);
  check("report says page is offline-ready", report.offlineReadyPage);
  resetOutsideHostLog();
  if (failures) { console.log(`${failures} failure(s)`); process.exit(1); }
  console.log("all privacy audit checks passed");
})();
