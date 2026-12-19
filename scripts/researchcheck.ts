// Offline checks for research.ts: the address safeguard, the page reader, the page fetcher against a
// local test server, the whole research run with a fake search, fake pages and a fake model, and the
// wording that starts one. Needs nothing running.
//
//   npx tsx scripts/researchcheck.ts
import * as fs from "fs";
import * as http from "http";
import * as os from "os";
import * as path from "path";
import * as zlib from "zlib";
import {
  RESEARCH_TRIGGER_PATTERN, extractResearchTopic, isBlockedAddress, resolvePublic, htmlToText, requestOnce, fetchPage, parsePlan, cleanNotes,
  cleanReport, assembleReport, shortAnswerOf, slugOf, saveReport, readReport, markdownToHtml, reportPage, runResearch, Source,
} from "../research";

let failed = 0;
const eq = (name: string, got: unknown, want: unknown) => {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) { failed++; console.log(`FAIL ${name}\n  got:  ${a}\n  want: ${b}`); }
};

(async () => {
  // ---- which addresses count as private ----
  for (const ip of ["127.0.0.1", "127.9.9.9", "10.0.0.5", "172.16.0.1", "172.31.255.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255", "198.18.0.1", "::1", "::", "fe80::1", "fc00::1", "fd12:3456::1", "::ffff:127.0.0.1", "::ffff:7f00:1", "::ffff:a00:1", "64:ff9b::7f00:1", "2002:7f00:1::", "ff02::1", "not an ip", ""]) {
    eq(`blocked: ${ip}`, isBlockedAddress(ip), true);
  }
  for (const ip of ["8.8.8.8", "1.1.1.1", "93.184.216.34", "172.15.0.1", "172.32.0.1", "100.63.0.1", "2606:4700:4700::1111", "2a00:1450:4009:81f::200e", "::ffff:8.8.8.8"]) {
    eq(`public: ${ip}`, isBlockedAddress(ip), false);
  }

  // ---- which addresses may be opened ----
  const lookupTo = (address: string) => async () => [{ address, family: address.includes(":") ? 6 : 4 }];
  const refused = async (url: string, lookup = lookupTo("93.184.216.34")) => "error" in await resolvePublic(url, lookup);
  eq("url: file", await refused("file:///etc/passwd"), true);
  eq("url: ftp", await refused("ftp://example.com/x"), true);
  eq("url: login in address", await refused("https://user:pw@example.com/"), true);
  eq("url: odd port", await refused("http://example.com:3000/api/chat"), true);
  eq("url: ollama port", await refused("http://example.com:11434/"), true);
  eq("url: localhost", await refused("http://localhost/"), true);
  eq("url: localhost port 80 via name", await refused("http://localhost:80/"), true);
  eq("url: loopback literal", await refused("http://127.0.0.1/"), true);
  eq("url: loopback as a number", await refused("http://2130706433/"), true);
  eq("url: loopback in hex", await refused("http://0x7f000001/"), true);
  eq("url: loopback shortened", await refused("http://127.1/"), true);
  eq("url: v6 loopback", await refused("http://[::1]/"), true);
  eq("url: v6 mapped loopback", await refused("http://[::ffff:127.0.0.1]/"), true);
  eq("url: home network", await refused("http://192.168.1.1/"), true);
  eq("url: cloud metadata", await refused("http://169.254.169.254/latest/meta-data/"), true);
  eq("url: .local name", await refused("http://printer.local/"), true);
  eq("url: bare name", await refused("http://router/"), true);
  eq("url: a public name that points at this PC", await refused("https://evil.example.com/", lookupTo("127.0.0.1")), true);
  eq("url: one of several addresses is private", await refused("https://mixed.example.com/", async () => [{ address: "93.184.216.34", family: 4 }, { address: "10.0.0.1", family: 4 }]), true);
  eq("url: lookup fails", await refused("https://nowhere.example.com/", async () => { throw new Error("ENOTFOUND"); }), true);
  const ok = await resolvePublic("https://example.com/page?q=1", lookupTo("93.184.216.34"));
  eq("url: a public site is allowed", "error" in ok ? ok.error : ok.address, "93.184.216.34");
  eq("url: a public literal is allowed", "error" in await resolvePublic("http://8.8.8.8/", lookupTo("x")), false);

  // ---- redirects are checked again ----
  const pageOk = { kind: "page" as const, body: "<html><title>T</title><body><p>" + "A real sentence about heat pumps. ".repeat(20) + "</p></body></html>", plain: false };
  const toPrivate = await fetchPage("https://example.com/", { lookup: lookupTo("93.184.216.34"), request: async () => ({ kind: "redirect", location: "http://127.0.0.1/admin" }) });
  eq("redirect to loopback is refused", toPrivate, { ok: false, reason: "a private address" });
  const toMetadata = await fetchPage("https://example.com/", { lookup: lookupTo("93.184.216.34"), request: async () => ({ kind: "redirect", location: "http://169.254.169.254/" }) });
  eq("redirect to metadata is refused", toMetadata, { ok: false, reason: "a private address" });
  let loops = 0;
  eq("redirect loop ends", await fetchPage("https://example.com/", { lookup: lookupTo("93.184.216.34"), request: async () => { loops++; return { kind: "redirect", location: "https://example.com/again" }; } }), { ok: false, reason: "too many redirects" });
  eq("redirect loop gave up after four tries", loops, 4);
  const followed: string[] = [];
  const good = await fetchPage("https://example.com/a", { lookup: lookupTo("93.184.216.34"), request: async t => { followed.push(t.url.pathname); return followed.length === 1 ? { kind: "redirect", location: "/b" } : pageOk; } });
  eq("a normal redirect is followed", [followed, good.ok && good.title], [["/a", "/b"], "T"]);

  // ---- the real request code, against a local server ----
  const big = "x".repeat(3_000_000);
  const server = http.createServer((req, res) => {
    const u = req.url ?? "";
    if (u === "/html") { res.setHeader("content-type", "text/html; charset=utf-8"); res.end("<title>Hi &amp; bye</title><p>hello</p>"); }
    else if (u === "/gzip") { res.setHeader("content-type", "text/html"); res.setHeader("content-encoding", "gzip"); res.end(zlib.gzipSync("<title>zipped</title><p>packed</p>")); }
    else if (u === "/plain") { res.setHeader("content-type", "text/plain"); res.end("just text"); }
    else if (u === "/pdf") { res.setHeader("content-type", "application/pdf"); res.end("%PDF-1.4"); }
    else if (u === "/big") { res.setHeader("content-type", "text/html"); res.end("<p>start</p>" + big); }
    else if (u === "/bomb") { res.setHeader("content-type", "text/html"); res.setHeader("content-encoding", "gzip"); res.end(zlib.gzipSync("<p>" + "y".repeat(50_000_000))); }
    else if (u === "/redir") { res.statusCode = 302; res.setHeader("location", "http://127.0.0.1/secret"); res.end(); }
    else if (u === "/404") { res.statusCode = 404; res.end("no"); }
    else if (u === "/slow") { /* never answers */ }
    else if (u === "/charset") { res.setHeader("content-type", "text/html; charset=iso-8859-1"); res.end(Buffer.from("<p>caf\xe9</p>", "latin1")); }
    else { res.statusCode = 500; res.end(); }
  });
  await new Promise<void>(r => server.listen(0, "127.0.0.1", r));
  const port = (server.address() as any).port;
  const hit = (p: string) => requestOnce({ url: new URL(`http://anything.example:${port}${p}`), address: "127.0.0.1", family: 4 });
  eq("request: html", await hit("/html"), { kind: "page", body: "<title>Hi &amp; bye</title><p>hello</p>", plain: false });
  eq("request: gzip is unpacked", await hit("/gzip"), { kind: "page", body: "<title>zipped</title><p>packed</p>", plain: false });
  eq("request: plain text", await hit("/plain"), { kind: "page", body: "just text", plain: true });
  eq("request: a pdf is refused", await hit("/pdf"), { kind: "error", reason: "not a web page (application/pdf)" });
  eq("request: a 404", await hit("/404"), { kind: "error", reason: "the site answered 404" });
  eq("request: a redirect is returned, not followed", await hit("/redir"), { kind: "redirect", location: "http://127.0.0.1/secret" });
  eq("request: latin-1 pages", await hit("/charset"), { kind: "page", body: "<p>café</p>", plain: false });
  const bigResult = await hit("/big");
  eq("request: a huge page is cut off at the size limit", [bigResult.kind, bigResult.kind === "page" && bigResult.body.length <= 2_100_000 && bigResult.body.startsWith("<p>start</p>")], ["page", true]);
  const bomb = await hit("/bomb");
  eq("request: a decompression bomb is cut off", [bomb.kind, bomb.kind === "page" && bomb.body.length <= 2_100_000], ["page", true]);
  server.close();
  server.closeAllConnections?.();

  // ---- reading a page ----
  const html = `<html><head><title>Heat &amp; pumps</title><script>var secret = 1;</script><style>p{color:red}</style></head>
    <body><nav><a href="/">Home</a><a href="/about">About us</a></nav><header><h1>How heat pumps work</h1></header>
    <article><p>A heat pump moves heat from outside to inside using a refrigerant.&nbsp;It is efficient.</p>
    <ul><li>Air source</li><li>Ground source</li></ul><!-- hidden comment -->
    <p>Cost: &pound;8,000 &#8211; &#x20AC;9,000 and more text to make this article long enough to be chosen over the whole page. ${"Filler sentence about efficiency and cost. ".repeat(25)}</p></article>
    <aside>Sign up to our newsletter</aside><footer>Copyright 2026</footer></body></html>`;
  const page = htmlToText(html);
  eq("page: title", page.title, "Heat & pumps");
  eq("page: scripts, styles, nav, aside and footer are gone", /secret|color:red|Home|newsletter|Copyright|hidden comment/.test(page.text), false);
  eq("page: the article is kept", page.text.includes("A heat pump moves heat from outside to inside using a refrigerant. It is efficient."), true);
  eq("page: list items", page.text.includes("- Air source\n- Ground source"), true);
  eq("page: entities", page.text.includes("£8,000 – €9,000"), true);
  eq("page: nothing html left", /<[a-z/]/i.test(page.text), false);

  // ---- the plan and the notes ----
  eq("plan: parsed", parsePlan('Sure! {"questions":[{"question":"What is it?","search":"x overview"},{"question":"Risks?","search":"x risks"}]}', "x"), [{ question: "What is it?", search: "x overview" }, { question: "Risks?", search: "x risks" }]);
  eq("plan: duplicate searches are dropped", parsePlan('{"questions":[{"question":"a","search":"same"},{"question":"b","search":"Same"},{"question":"c","search":"other"}]}', "x").length, 2);
  eq("plan: at most six", parsePlan(JSON.stringify({ questions: Array.from({ length: 9 }, (_, i) => ({ question: `q${i}`, search: `s${i}` })) }), "x").length, 6);
  eq("plan: junk falls back to a plain plan", parsePlan("I can't do that", "heat pumps").map(p => p.search), ["heat pumps overview", "heat pumps latest", "heat pumps comparison", "heat pumps problems criticism"]);
  eq("notes: NONE", cleanNotes("NONE"), null);
  eq("notes: none with a full stop", cleanNotes("None."), null);
  eq("notes: bullets are kept, chatter is not", cleanNotes("Here are the notes:\n- Costs about £8,000 installed\n* Lasts 15 years or more"), "- Costs about £8,000 installed\n- Lasts 15 years or more");

  // ---- the report ----
  const src = (n: number, kind: "page" | "snippet" = "page"): Source => ({ n, title: `Source ${n}`, url: `https://s${n}.example.com/`, kind, notes: "- a fact" });
  eq("cite: bad numbers removed, good kept", cleanReport("Heat pumps work [1]. Costs vary [2][7]. Odd [0] and [3, 9].", 3), "Heat pumps work [1]. Costs vary [2]. Odd  and [3].");
  eq("cite: a Sources list from the model is cut", cleanReport("# T\n\nBody [1].\n\n## Sources\n1. made up https://fake.example", 3), "# T\n\nBody [1].");
  eq("cite: tool tags are removed", cleanReport("Hello [SEARCH: something] there", 1), "Hello  there");
  const stats = { questions: 4, pagesTried: 9, pagesRead: 2, snippets: 1 };
  const md = assembleReport("# Heat pumps\n\n**Short answer:** They move heat [1]. They are efficient.\n\n## How\nIt works [2].", "heat pumps", [src(1), src(2), src(3, "snippet")], stats, "2026-12-18");
  eq("report: starts with the title", md.split("\n")[0], "# Heat pumps");
  eq("report: says how it was made", md.includes("from 2 web pages and 1 search snippet"), true);
  eq("report: sources are listed with their addresses", md.includes("1. Source 1 — https://s1.example.com/\n2. Source 2 — https://s2.example.com/\n3. Source 3 — https://s3.example.com/ (search snippet only; the page couldn't be read)"), true);
  eq("report: no title gets one", assembleReport("Just text [1].", "heat pumps", [src(1)], stats, "2026-12-18").startsWith("# Research report: heat pumps"), true);
  eq("short answer", shortAnswerOf(md), "They move heat. They are efficient.");
  eq("short answer: falls back to the first paragraph", shortAnswerOf("# T\n\n*Written by Noah*\n\nFirst **real** paragraph [1].\n\nSecond."), "First real paragraph.");
  eq("slug", slugOf("Heat pumps: are they worth it?!", "2026-12-18"), "2026-12-18-heat-pumps-are-they-worth-it");
  eq("slug: empty topic", slugOf("???", "2026-12-18"), "2026-12-18-report");

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "noah-reports-"));
  const n1 = saveReport(dir, "2026-12-18-x", "# one"), n2 = saveReport(dir, "2026-12-18-x", "# two");
  eq("saved: second report gets its own name", [n1, n2], ["2026-12-18-x", "2026-12-18-x-2"]);
  eq("saved: read back", readReport(dir, n2), "# two");
  eq("saved: path tricks are refused", [readReport(dir, "../secret"), readReport(dir, "..\\x"), readReport(dir, "a/b"), readReport(dir, "")], [null, null, null, null]);

  const html2 = markdownToHtml("# T <script>alert(1)</script>\n\nA **bold** claim [1] and *it* with <b>tags</b>.\n\n- one\n- two\n\n## Sources\n\n1. Page — https://a.example.com/x?a=1&b=2");
  eq("html: script is escaped", html2.includes("<script>"), false);
  eq("html: raw tags are escaped", html2.includes("&lt;b&gt;tags&lt;/b&gt;"), true);
  eq("html: bold, italic, list, citation link", [html2.includes("<strong>bold</strong>"), html2.includes("<em>it</em>"), html2.includes("<ul>\n<li>one</li>"), html2.includes('<a class="cite" href="#s1">[1]</a>')], [true, true, true, true]);
  eq("html: sources get anchors and links", html2.includes('<li id="s1" value="1">') && html2.includes('href="https://a.example.com/x?a=1&amp;b=2"'), true);
  eq("html: a javascript link is not made", markdownToHtml("[x](javascript:alert(1))").includes('href="javascript'), false);
  eq("html: page wraps it", reportPage("# Hi", "Hi").includes("<main>\n<h1>Hi</h1>"), true);
  fs.rmSync(dir, { recursive: true, force: true });

  // ---- a whole run, with a fake search, fake pages and a fake model ----
  const longText = "Heat pumps move heat using a refrigerant and are efficient. ".repeat(20);
  let llmCalls = 0;
  const reportDir = fs.mkdtempSync(path.join(os.tmpdir(), "noah-run-"));
  const fakeLlm = async (prompt: string) => {
    llmCalls++;
    if (prompt.startsWith("You are planning")) return JSON.stringify({ questions: [{ question: "What are they?", search: "hp overview" }, { question: "What do they cost?", search: "hp cost" }, { question: "What are the risks?", search: "hp risks" }] });
    if (prompt.startsWith("You are taking research notes")) return prompt.includes("IRRELEVANT PAGE") ? "NONE" : "- Heat pumps use a refrigerant\n- They are efficient";
    return "# Heat pumps explained\n\n**Short answer:** They are efficient heaters [1].\n\n## Basics\nThey use a refrigerant [1][2][9]. " + "More detail about how the cycle works and what it costs to run [2]. ".repeat(6) + "\n\n## What's uncertain or missing\nCosts vary.\n\n## Sources\n1. invented https://fake.example/";
  };
  const fakeSearch = async (q: string) => q === "hp overview"
    ? [{ title: "A", description: "d".repeat(80), url: "https://a.example.com/1" }, { title: "B", description: "d".repeat(80), url: "https://b.example.com/2" }, { title: "Broken", description: "A snippet that is long enough to be used as thin evidence when the page itself fails to open.", url: "https://broken.example.com/3" }]
    : q === "hp cost"
      ? [{ title: "A again", description: "x", url: "https://a.example.com/1#top" }, { title: "C", description: "d".repeat(80), url: "https://c.example.com/4" }, { title: "Off topic", description: "d".repeat(80), url: "https://off.example.com/5" }]
      : [];
  const fakeFetch = async (url: string) => url.includes("broken") ? { ok: false as const, reason: "timed out" } : url.includes("off.") ? { ok: true as const, url, title: "Off", text: "IRRELEVANT PAGE " + longText } : { ok: true as const, url, title: "Page " + url, text: longText };
  const steps: string[] = [];
  const run = await runResearch("heat pumps", { reportsDir: reportDir, today: "2026-12-18", onStep: s => steps.push(s), deps: { search: fakeSearch, fetchPage: fakeFetch, llm: fakeLlm } });
  if (!run.ok) { failed++; console.log("FAIL run: expected a report, got: " + run.reason); }
  else {
    eq("run: stats", run.stats, { questions: 3, pagesTried: 5, pagesRead: 3, snippets: 1 });
    eq("run: repeated address was read once", run.sources.filter(s => s.url.includes("a.example.com/1")).length, 1);
    eq("run: a page with nothing relevant is not a source", run.sources.some(s => s.url.includes("off.example.com")), false);
    eq("run: a page that couldn't be opened is a snippet source, and says so", run.sources.find(s => s.url.includes("broken"))?.kind, "snippet");
    eq("run: the model's made-up sources list is gone", run.markdown.includes("fake.example"), false);
    eq("run: a citation to a source that doesn't exist is gone", run.markdown.includes("[9]"), false);
    eq("run: the real sources are listed", run.markdown.includes("## Sources") && run.markdown.includes("https://c.example.com/4"), true);
    eq("run: short answer and title", [run.shortAnswer, run.title], ["They are efficient heaters.", "Heat pumps explained"]);
    eq("run: saved and readable", readReport(reportDir, run.name)?.startsWith("# Heat pumps explained"), true);
    eq("run: progress was reported", [steps[0], steps.some(s => s.startsWith("searching for")), steps.some(s => s.startsWith("writing the report"))], ["planning the research", true, true]);
  }

  // not enough to go on: no confident report
  llmCalls = 0;
  const thin = await runResearch("an obscure thing", { reportsDir: reportDir, today: "2026-12-18", deps: { search: async () => [{ title: "Only", description: "d".repeat(80), url: "https://only.example.com/" }], fetchPage: async () => ({ ok: false, reason: "timed out" }), llm: fakeLlm } });
  eq("thin: refuses to write a report", [thin.ok, thin.ok ? "" : /isn't enough for a report I'd trust/.test(thin.reason)], [false, true]);
  eq("thin: and didn't ask the model to write one", llmCalls, 1);   // only the plan

  // out of time: stops searching but still writes from what it has
  let clock = 0;
  const searched: string[] = [];
  const hurried = await runResearch("heat pumps", { reportsDir: reportDir, today: "2026-12-18", budgetMs: 1000, deps: { now: () => clock, search: async q => { searched.push(q); clock += 600; return fakeSearch(q); }, fetchPage: fakeFetch, llm: fakeLlm } });
  eq("time: gave up on later questions once past 70% of the budget", [hurried.ok, searched.length], [true, 2]);
  fs.rmSync(reportDir, { recursive: true, force: true });

  // ---- what the report is about ----
  for (const [m, topic] of [
    ["do a deep research report on heat pumps", "heat pumps"],
    ["Can you do deep research on the best 3D printers?", "the best 3D printers"],
    ["write me a report on the history of Belfast please", "the history of Belfast"],
    ["research quantum computing thoroughly", "quantum computing"],
    ["research the history of the bicycle in depth.", "the history of the bicycle"],
    ["give me a detailed report about EV batteries for me", "EV batteries"],
    ["do a deep research report", null],
    ["do a deep research report on it", null],
  ] as [string, string | null][]) {
    eq(`topic: ${m}`, extractResearchTopic(m), topic);
  }

  // ---- what starts a report ----
  for (const m of ["do a deep research report on heat pumps", "Can you do deep research on the best 3D printers?", "write me a report on the history of Belfast", "give me a detailed report about EV batteries", "research quantum computing thoroughly", "I want an in-depth research on solar panels", "make a research report about sleep", "do a report on the Roman empire", "prepare a short briefing on the housing market", "research the history of the bicycle in depth", "put together a one page report on tide pools"]) {
    eq(`starts: ${m}`, RESEARCH_TRIGGER_PATTERN.test(m), true);
  }
  for (const m of ["search for the weather in Belfast", "what's the latest news", "do a deep search for Belfast museums", "I did some research on my own yesterday", "report a bug", "the report said it was fine", "what did the research report say", "who won the match", "I'll research that later", "tell me about heat pumps", "make a 3D model of a fox", "generate a picture of a fox"]) {
    eq(`does not start: ${m}`, RESEARCH_TRIGGER_PATTERN.test(m), false);
  }

  console.log(failed ? `${failed} research check(s) failed` : "all research checks passed");
  process.exit(failed ? 1 : 0);
})();
