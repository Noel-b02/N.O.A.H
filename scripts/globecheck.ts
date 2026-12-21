// Offline tests for the globe launcher (globe.ts): no real process, network or files.
import * as fs from "fs";
import * as path from "path";
import { EventEmitter } from "events";
import { checkInstalled, ensureKeysFile, filledKeys, keyStatus, keysFile, openKeysFile, createGlobe, frameAncestors, globeDir, globeEmbeddable, globeEnv, globeRunning, GLOBE_PORT } from "../globe";
// @ts-ignore: a plain script, run by node on its own
import { allowFraming, isMainPage, noahFraming } from "../globe-serve.mjs";

let failures = 0;
const check = (name: string, ok: boolean, detail = "") => { if (!ok) { failures++; console.log(`FAIL ${name} ${detail}`); } };

const root = path.join("C:", "Users", "x", "Desktop", "N.O.A.H");
check("default folder sits next to Noah's", globeDir({}, root) === path.join("C:", "Users", "x", "Desktop", "gods-eye-view"), globeDir({}, root));
check("GLOBE_DIR wins", globeDir({ GLOBE_DIR: "D:\\tools\\gev" }, root) === path.resolve("D:\\tools\\gev"));

// ---- installed? ----
const dir = "G:/gev";
const files = new Map<string, string>();
const exists = (p: string) => files.has(path.normalize(p));
const read = (p: string) => files.get(path.normalize(p)) ?? "";
const put = (p: string, text = "") => files.set(path.normalize(p), text);
check("missing folder", !checkInstalled(dir, exists, read).ok);
put(`${dir}/package.json`, JSON.stringify({ name: "something-else" }));
check("some other project is not it", /isn't God's Eye View/.test(checkInstalled(dir, exists, read).why ?? ""));
put(`${dir}/package.json`, JSON.stringify({ name: "gods-eye-view" }));
check("packages missing", /aren't installed/.test(checkInstalled(dir, exists, read).why ?? ""));
put(`${dir}/node_modules/vite/bin/vite.js`);
check("installed", checkInstalled(dir, exists, read).ok);

// ---- what it is allowed to see ----
const ANC = frameAncestors(3000);
const env = globeEnv({ PATH: "p", TELEGRAM_BOT_TOKEN: "secret", AUDD_API_TOKEN: "secret2", OPENAI_API_KEY: "k", PORT: "3000", USERPROFILE: "u" }, ANC);
check("only Noah's own address may frame it", env.NOAH_FRAME_ANCESTORS === "http://localhost:3000 http://127.0.0.1:3000" && !/\*/.test(env.NOAH_FRAME_ANCESTORS ?? "*"));

// ---- the one change made to the globe's server ----
check("only the main page", isMainPage("/") && isMainPage("/?v=1") && isMainPage("/index.html") && !isMainPage("/api/key-setup") && !isMainPage("/panel/") && !isMainPage("/settings.html"));
const swapped = allowFraming("default-src 'self'; frame-ancestors 'none'; object-src 'none'", frameAncestors(3000));
check("only the framing rule changes", swapped === "default-src 'self'; object-src 'none'; frame-ancestors http://localhost:3000 http://127.0.0.1:3000", swapped);
function headersFor(url: string, ancestors: string): Record<string, string> {
  const got: Record<string, string> = {};
  const res: any = { setHeader: (n: string, v: string) => { got[n.toLowerCase()] = v; return res; } };
  let handler: any = null;
  noahFraming(ancestors).configureServer({ middlewares: { use: (h: any) => { handler = h; } } });
  if (handler) handler({ url }, res, () => {});
  res.setHeader("X-Frame-Options", "DENY");                                   // what the globe's server then does
  res.setHeader("Content-Security-Policy", "script-src 'self'; frame-ancestors 'none'");
  return got;
}
const main = headersFor("/", frameAncestors(3000));
check("Noah may frame the main page, other rules kept", !("x-frame-options" in main) && main["content-security-policy"] === `script-src 'self'; frame-ancestors ${frameAncestors(3000)}`, JSON.stringify(main));
const other = headersFor("/api/key-setup", frameAncestors(3000));
check("everything else stays unframable", other["x-frame-options"] === "DENY" && /frame-ancestors 'none'/.test(other["content-security-policy"]));
const unset = headersFor("/", "");
check("without Noah's address nothing changes", unset["x-frame-options"] === "DENY");
check("no Noah secrets reach it", !("TELEGRAM_BOT_TOKEN" in env) && !("AUDD_API_TOKEN" in env) && !("OPENAI_API_KEY" in env));
check("its port is its own, not Noah's", env.PORT === String(GLOBE_PORT) && env.PORT !== "3000");
check("it only listens on this PC", env.HOST === "localhost");
check("basic variables pass through", env.PATH === "p" && env.USERPROFILE === "u");

// ---- running? ----
const page = (text: string) => async () => ({ ok: true, text: async () => text });
(async () => {
  check("recognises the globe", await globeRunning(page("<title>God's Eye View</title>")));
  check("some other site on the port is not it", !(await globeRunning(page("<title>Something else</title>"))));
  check("nothing there", !(await globeRunning(async () => { throw new Error("refused"); })));

  // ---- may Noah's page frame it? ----
  const withHeaders = (csp: string, xfo?: string) => async () => ({ ok: true, text: async () => "", headers: { get: (n: string) => (n === "content-security-policy" ? csp : n === "x-frame-options" ? (xfo ?? null) : null) } });
  check("allowed when it names Noah's address", await globeEmbeddable(ANC, withHeaders("default-src 'self'; frame-ancestors http://localhost:3000 http://127.0.0.1:3000")));
  check("refused when it forbids framing", !(await globeEmbeddable(ANC, withHeaders("default-src 'self'; frame-ancestors 'none'", "DENY"))));
  check("refused when it names someone else", !(await globeEmbeddable(ANC, withHeaders("frame-ancestors http://localhost:9999"))));
  check("refused when it can't be reached", !(await globeEmbeddable(ANC, async () => { throw new Error("refused"); })));

  // ---- starting ----
  function fakeChild() {
    const c: any = new EventEmitter();
    c.stdout = new EventEmitter(); c.stderr = new EventEmitter(); c.pid = 4242; c.killed = false;
    return c;
  }
  let up = false;
  const spawned: any[] = [];
  const killed: number[] = [];
  const g = createGlobe({
    dir, exists, read, node: "node.exe",
    fetchImpl: async () => ({ ok: up, text: async () => (up ? "God's Eye View" : ""), headers: { get: (n: string) => (n === "content-security-policy" ? `frame-ancestors ${ANC}` : null) } }),
    spawnImpl: ((cmd: string, args: string[], opts: any) => { const c = fakeChild(); spawned.push({ cmd, args, opts, c }); setTimeout(() => { up = true; }, 50); return c; }) as any,
    killTree: c => { killed.push(c.pid as number); },
    sleep: ms => new Promise(r => setTimeout(r, Math.min(ms, 20))),
  });
  const [a, b] = await Promise.all([g.open(), g.open()]);
  check("two clicks at once start it once", spawned.length === 1, String(spawned.length));
  check("start succeeds with the right addresses", a.ok && b.ok && a.url === `http://localhost:${GLOBE_PORT}/`, JSON.stringify(a));
  check("the child is told who may frame it", spawned[0].opts.env.NOAH_FRAME_ANCESTORS === ANC);
  check("it runs Noah's launcher for the globe, in the globe's folder", spawned[0].args[0].endsWith("globe-serve.mjs") && fs.existsSync(spawned[0].args[0]) && spawned[0].args[1] === dir && path.normalize(spawned[0].opts.cwd) === path.normalize(dir));
  check("the launcher won't move to another port", /strictPort: true/.test(fs.readFileSync(spawned[0].args[0], "utf8")));
  check("the child gets the clean environment", !("TELEGRAM_BOT_TOKEN" in spawned[0].opts.env) && spawned[0].opts.env.HOST === "localhost");
  const again = await g.open();
  check("already running: no second start", again.ok && again.started === false && spawned.length === 1);
  g.stop();
  check("stop kills the whole process tree", killed.join() === "4242");

  // already running, but started without permission to be framed: restarted if it is the globe's own server
  let stopped = 0; let fixed = false;
  const stray = createGlobe({
    dir, exists, read, node: "node.exe", sleep: async () => {},
    reclaim: () => { stopped++; return true; },
    fetchImpl: async () => ({ ok: true, text: async () => "God's Eye View", headers: { get: (n: string) => (n === "content-security-policy" ? (fixed ? `frame-ancestors ${ANC}` : "frame-ancestors 'none'") : n === "x-frame-options" && !fixed ? "DENY" : null) } }),
    spawnImpl: (() => { fixed = true; return fakeChild(); }) as any,
  });
  const sr = await stray.open();
  check("a wrongly started globe is stopped and restarted", stopped === 1 && sr.ok && fixed, JSON.stringify(sr));
  const unfixable = createGlobe({
    dir, exists, read, sleep: async () => {}, reclaim: () => false,
    fetchImpl: async () => ({ ok: true, text: async () => "God's Eye View", headers: { get: (n: string) => (n === "content-security-policy" ? "frame-ancestors 'none'" : null) } }),
    spawnImpl: (() => { throw new Error("must not start a second one"); }) as any,
  });
  const ur = await unfixable.open();
  check("if it can't be taken over, it says so and starts nothing", !ur.ok && /started some other way/.test(ur.error ?? ""), JSON.stringify(ur));

  // ---- the globe's API keys ----
  const secret = "SECRET-VALUE-123";
  const envText = [`AISSTREAM_API_KEY=${secret}`, "GOOGLE_MAPS_API_KEY=", "# LL2_API_TOKEN=commented", `CESIUM_ION_TOKEN="quoted-value"  # note`, "OPENSKY_CLIENT_ID = spaced", "OPENSKY_CLIENT_SECRET=", "PORT=4173"].join("\r\n");
  const filled = filledKeys(envText);
  check("a filled key counts", filled.has("AISSTREAM_API_KEY") && filled.has("CESIUM_ION_TOKEN") && filled.has("OPENSKY_CLIENT_ID"));
  check("blank, commented and missing keys don't count", !filled.has("GOOGLE_MAPS_API_KEY") && !filled.has("LL2_API_TOKEN") && !filled.has("OPENSKY_CLIENT_SECRET"));
  put(keysFile(dir), envText);
  const ks = keyStatus(dir, read, exists);
  check("status lists names and set/not set", ks.keys.find(k => k.name === "AISSTREAM_API_KEY")?.set === true && ks.keys.find(k => k.name === "GOOGLE_MAPS_API_KEY")?.set === false);
  check("status never contains a key value", !JSON.stringify(ks).includes(secret) && !JSON.stringify(ks).includes("quoted-value"));
  files.delete(path.normalize(keysFile(dir)));
  check("no file yet reads as nothing set", keyStatus(dir, read, exists).keys.every(k => !k.set) && !keyStatus(dir, read, exists).exists);
  const copied: string[] = []; let locked = "";
  put(`${dir}/.env.example`, "AISSTREAM_API_KEY=");
  const made = ensureKeysFile(dir, exists, (from, to) => { copied.push(`${path.basename(from)}>${path.basename(to)}`); put(to, "x"); }, f => { locked = f; });
  check("the keys file is made from the globe's template and locked to you", made.ok && made.created && copied.join() === ".env.example>.env" && locked === keysFile(dir));
  const againMade = ensureKeysFile(dir, exists, () => { throw new Error("must not overwrite"); });
  check("an existing keys file is never overwritten", againMade.ok && !againMade.created);
  files.delete(path.normalize(`${dir}/.env.example`)); files.delete(path.normalize(keysFile(dir)));
  check("no template means a clear error", !ensureKeysFile(dir, exists).ok);
  let opened: any = null;
  openKeysFile("G:/gev/.env", ((cmd: string, args: string[]) => { opened = { cmd, args }; const c: any = new EventEmitter(); c.unref = () => {}; return c; }) as any);
  check("it opens exactly that file", opened && opened.args.length === 1 && opened.args[0] === "G:/gev/.env");

  // not installed
  files.clear();
  const missing = createGlobe({ dir, exists, read, fetchImpl: async () => { throw new Error("down"); } });
  const r = await missing.open();
  check("not installed says so and starts nothing", !r.ok && /isn't ready/.test(r.error ?? ""), JSON.stringify(r));
  const st = await missing.status();
  check("status reports it", !st.installed && !st.running && !!st.problem);

  // the port is taken: vite exits saying so
  put(`${dir}/package.json`, JSON.stringify({ name: "gods-eye-view" })); put(`${dir}/node_modules/vite/bin/vite.js`);
  const busy = createGlobe({
    dir, exists, read, node: "node.exe",
    fetchImpl: async () => ({ ok: false, text: async () => "" }),
    spawnImpl: (() => { const c = fakeChild(); setTimeout(() => { c.stderr.emit("data", Buffer.from("Error: Port 4173 is already in use")); c.emit("exit", 1, null); }, 30); return c; }) as any,
    sleep: ms => new Promise(r => setTimeout(r, Math.min(ms, 20))),
  });
  const br = await busy.open();
  check("a busy port is explained", !br.ok && /used by something else/.test(br.error ?? ""), JSON.stringify(br));

  // static: server and page wiring
  const server = fs.readFileSync(path.join(__dirname, "..", "server.ts"), "utf8");
  check("server stops the globe on both exit paths", (server.match(/globe\.stop\(\)/g) ?? []).length >= 2);
  check("server has the two routes", server.includes("app.get('/api/globe'") && server.includes("app.post('/api/globe/open'"));
  const html = fs.readFileSync(path.join(__dirname, "..", "public", "index.html"), "utf8");
  const frameTag = html.match(/<iframe id="globe-frame"[\s\S]*?<\/iframe>/)?.[0] ?? "";
  check("page has the GLOBE button and a panel inside the window", html.includes('id="open-globe-btn"') && html.includes('id="globe-panel"') && frameTag !== "");
  check("the frame is sandboxed and can't move Noah's window", /sandbox="[^"]*allow-scripts/.test(frameTag) && !/allow-top-navigation/.test(frameTag));
  check("the frame gets no microphone, camera or location", !/allow="[^"]*(microphone|camera|geolocation)/.test(frameTag));
  check("the frame has no address written into the page (it comes from Noah's server)", !/\ssrc=/.test(frameTag) && !/<iframe[^>]*(4173|gods-eye)/i.test(html) && html.includes("frame.src = data.url"));
  check("the page has no place to type a key", !/<input[^>]*globe/i.test(html) && !/id="globe-keys"[\s\S]{0,1500}<(input|textarea)/.test(html));
  check("server has the two key routes and never sends a value", server.includes("app.get('/api/globe/keys'") && server.includes("app.post('/api/globe/keys/open'") && !/res\.json\([^)]*readFileSync/.test(server));
  check("the full version opens in a tab with no handle back", html.includes("'noopener'") && html.includes("openGlobeInTab"));
  check("the page doesn't act on messages from the frame", !/addEventListener\(\s*['"]message['"]/.test(html));

  if (failures) { console.log(`${failures} failure(s)`); process.exit(1); }
  console.log("all globe checks passed");
})();
