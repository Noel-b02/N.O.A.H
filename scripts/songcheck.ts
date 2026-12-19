// Offline checks for songs.ts: the wording that starts a song question, how AudD's answers are read,
// what gets sent (and that the key never shows up in an error), and what Noah says back. A fake AudD
// stands in for the real one, so nothing is sent anywhere and no key is needed.
//
//   npx tsx scripts/songcheck.ts
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import {
  SONG_TRIGGER_PATTERN, parseAuddReply, recognizeSong, songReply, MAX_SONG_BYTES,
  parseShazamHelperOutput, makeShazamRunner, shazamHelper, songServiceReady, identifySong, ShazamRunner,
} from "../songs";

let failed = 0;
const eq = (name: string, got: unknown, want: unknown) => {
  const a = JSON.stringify(got), b = JSON.stringify(want);
  if (a !== b) { failed++; console.log(`FAIL ${name}\n  got:  ${a}\n  want: ${b}`); }
};

(async () => {
  // ---- what starts a song question ----
  for (const m of ["what song is this?", "What's this song?", "what is this song called", "what song is playing", "which track is this", "shazam this", "Can you shazam this for me?", "who sings this?", "who sang that", "who's this by?", "identify this song", "name this tune", "what's playing right now?", "can you tell me what song this is", "what's the name of this song"]) {
    eq(`starts: ${m}`, SONG_TRIGGER_PATTERN.test(m), true);
  }
  for (const m of ["I love this song", "what's playing at the cinema tonight?", "play some jazz", "who wrote Yesterday by the Beatles?", "what's this error about?", "what is this?", "who made this model?", "tell me about that song", "my favourite song is on", "what's on tonight", "sing me a song"]) {
    eq(`does not start: ${m}`, SONG_TRIGGER_PATTERN.test(m), false);
  }

  // ---- how AudD's answers are read ----
  const match = parseAuddReply({ status: "success", result: { artist: "Queen", title: "Bohemian Rhapsody", album: "A Night at the Opera", release_date: "1975-10-31", label: "EMI", timecode: "01:02", song_link: "https://lis.tn/BohemianRhapsody" } });
  eq("match", match, { ok: true, song: { title: "Bohemian Rhapsody", artist: "Queen", album: "A Night at the Opera", year: "1975", link: "https://lis.tn/BohemianRhapsody" } });
  eq("match reply", songReply(match), `That's "Bohemian Rhapsody" by Queen (from A Night at the Opera, 1975).`);
  eq("reply has no link", /https?:/.test(songReply(match)), false);

  const plain = parseAuddReply({ status: "success", result: { artist: "Adele", title: "Hello", album: "Hello" } });
  eq("album same as title dropped", plain.ok && plain.song.album, null);
  eq("plain reply", songReply(plain), `That's "Hello" by Adele.`);
  eq("link must be https", parseAuddReply({ status: "success", result: { title: "X", artist: "Y", song_link: "javascript:alert(1)" } }), { ok: true, song: { title: "X", artist: "Y", album: null, year: null, link: null } });
  eq("no result", parseAuddReply({ status: "success", result: null }), { ok: false, kind: "no-match", detail: "" });
  eq("result without a title", parseAuddReply({ status: "success", result: { artist: "Someone" } }).ok, false);
  eq("bad key", (parseAuddReply({ status: "error", error: { error_code: 900, error_message: "Wrong API token" } }) as any).kind, "bad-key");
  eq("limit", (parseAuddReply({ status: "error", error: { error_code: 901, error_message: "Your request limit has been reached" } }) as any).kind, "limit");
  eq("unreadable audio", (parseAuddReply({ status: "error", error: { error_code: 300, error_message: "Recognition failed: could not decode the audio file" } }) as any).kind, "unreadable");
  eq("unknown error", (parseAuddReply({ status: "error", error: { error_code: 1, error_message: "Something odd" } }) as any).kind, "error");
  eq("not an object", (parseAuddReply("nope") as any).kind, "error");
  eq("null body", (parseAuddReply(null) as any).kind, "error");

  // ---- what is sent ----
  const clip = Buffer.alloc(50_000, 1);
  let sent: { url: string; token: string | null; fileName: string | null; fileType: string | null; fileSize: number } | null = null;
  const fake = (reply: unknown, status = 200) => async (url: string, init: any) => {
    const form = init.body as FormData;
    const file = form.get("file") as File | null;
    sent = { url, token: form.get("api_token") as string | null, fileName: file?.name ?? null, fileType: file?.type ?? null, fileSize: file?.size ?? 0 };
    return { ok: status < 400, status, json: async () => reply };
  };
  const found = await recognizeSong(clip, "audio/wav", { token: " secret-token ", fetchImpl: fake({ status: "success", result: { artist: "A", title: "T" } }) });
  eq("sent: matched", found.ok, true);
  eq("sent: request", sent, { url: "https://api.audd.io/", token: "secret-token", fileName: "clip.wav", fileType: "audio/wav", fileSize: 50_000 });
  await recognizeSong(clip, "audio/ogg", { token: "k", fetchImpl: fake({ status: "success", result: null }) });
  eq("sent: ogg name", (sent as any).fileName, "clip.ogg");
  await recognizeSong(clip, "audio/mpeg", { token: "k", fetchImpl: fake({ status: "success", result: null }) });
  eq("sent: mp3 name", (sent as any).fileName, "clip.mp3");

  // ---- what is NOT sent, and failures ----
  sent = null;
  const noKey = await recognizeSong(clip, "audio/wav", { token: undefined, fetchImpl: fake({}) });
  eq("no key: kind", (noKey as any).kind, "no-key");
  eq("no key: nothing sent", sent, null);
  eq("blank key", ((await recognizeSong(clip, "audio/wav", { token: "   ", fetchImpl: fake({}) })) as any).kind, "no-key");
  eq("tiny clip", ((await recognizeSong(Buffer.alloc(100), "audio/wav", { token: "k", fetchImpl: fake({}) })) as any).kind, "unreadable");
  eq("huge clip", ((await recognizeSong(Buffer.alloc(MAX_SONG_BYTES + 1), "audio/wav", { token: "k", fetchImpl: fake({}) })) as any).kind, "unreadable");
  eq("tiny/huge: nothing sent", sent, null);

  const secret = "very-secret-key-123";
  const broke = await recognizeSong(clip, "audio/wav", { token: secret, fetchImpl: async () => { throw new Error(`connect failed for api_token=${secret}`); } });
  eq("network failure: kind", (broke as any).kind, "network");
  eq("network failure: key not in message", JSON.stringify(broke).includes(secret) || songReply(broke).includes(secret), false);
  const timedOut = await recognizeSong(clip, "audio/wav", { token: secret, fetchImpl: async () => { const e: any = new Error("t"); e.name = "TimeoutError"; throw e; } });
  eq("timeout wording", (timedOut as any).detail, "AudD took too long to answer");
  const html = await recognizeSong(clip, "audio/wav", { token: "k", fetchImpl: async () => ({ ok: false, status: 502, json: async () => { throw new Error("not json"); } }) });
  eq("bad gateway", [(html as any).kind, (html as any).detail], ["network", "AudD answered HTTP 502"]);

  // ---- the Shazam helper's answers ----
  eq("helper: match", parseShazamHelperOutput(JSON.stringify({ match: { title: "Hello", artist: "Adele", album: "25", year: "2015", link: "https://www.shazam.com/track/1" } })),
    { match: { title: "Hello", artist: "Adele", album: "25", year: "2015", link: "https://www.shazam.com/track/1" } });
  eq("helper: odd fields dropped", parseShazamHelperOutput(JSON.stringify({ match: { title: "Hello", artist: "", album: "hello", year: "soon", link: "http://x" } })),
    { match: { title: "Hello", artist: "an artist I couldn't read", album: null, year: null, link: null } });
  eq("helper: no match", parseShazamHelperOutput('{"match": null}'), { match: null });
  eq("helper: match without a title", parseShazamHelperOutput('{"match": {"artist": "X"}}'), { match: null });
  eq("helper: error", parseShazamHelperOutput('{"error": "ClientError: boom"}'), { error: "ClientError: boom" });
  eq("helper: garbage", "error" in parseShazamHelperOutput("Traceback (most recent call last):"), true);
  eq("helper: empty", "error" in parseShazamHelperOutput(""), true);
  eq("helper: not an object", "error" in parseShazamHelperOutput("42"), true);

  // ---- the helper process: a stand-in script run by node, on a temporary file that must be deleted ----
  const work = fs.mkdtempSync(path.join(os.tmpdir(), "songcheck-"));
  const script = (name: string, body: string) => { const p = path.join(work, name); fs.writeFileSync(p, body); return p; };
  const tmpBefore = () => fs.readdirSync(os.tmpdir()).filter(f => f.startsWith("noah-song-")).length;
  const before = tmpBefore();
  const okScript = script("ok.js", `const fs=require("fs");const size=fs.statSync(process.argv[2]).size;console.log("noise on a line before");console.log(JSON.stringify({match:{title:"T"+size,artist:"A"}}));`);
  const ran = await makeShazamRunner(process.execPath, okScript)(clip, "audio/wav");
  eq("runner: gets the clip", ran, { match: { title: "T50000", artist: "A", album: null, year: null, link: null } });
  eq("runner: temp file deleted", tmpBefore(), before);
  const crash = await makeShazamRunner(process.execPath, script("crash.js", "process.exit(3)"))(clip, "audio/wav");
  eq("runner: crash", crash, { error: "the Shazam helper couldn't run" });
  const slow = await makeShazamRunner(process.execPath, script("slow.js", "setTimeout(()=>{}, 20000)"), 400)(clip, "audio/wav");
  eq("runner: timeout", slow, { error: "the Shazam helper took too long" });
  eq("runner: temp files deleted after failures", tmpBefore(), before);
  eq("runner: missing program", await makeShazamRunner(path.join(work, "nope.exe"), okScript)(clip, "audio/wav"), { error: "the Shazam helper couldn't run" });
  eq("helper not installed here", shazamHelper(work), null);
  fs.rmSync(work, { recursive: true, force: true });

  // ---- which service answers ----
  let shazamCalls = 0, auddCalls = 0;
  const runner = (answer: any): ShazamRunner => async () => { shazamCalls++; return answer; };
  const audd = async () => { auddCalls++; return { ok: true, status: 200, json: async () => ({ status: "success", result: { artist: "Backup", title: "Song" } }) }; };
  const reset = () => { shazamCalls = 0; auddCalls = 0; };
  const hit = { match: { title: "Free", artist: "Shazam", album: null, year: null, link: null } };

  let r = await identifySong(clip, "audio/wav", { token: "k", shazam: runner(hit), fetchImpl: audd });
  eq("pick: shazam match", [r.ok && r.via, r.ok && r.song.title, shazamCalls, auddCalls], ["shazam", "Free", 1, 0]);
  reset();
  r = await identifySong(clip, "audio/wav", { token: "k", shazam: runner({ match: null }), fetchImpl: audd });
  eq("pick: shazam no match does not spend an AudD request", [r.ok, (r as any).kind, shazamCalls, auddCalls], [false, "no-match", 1, 0]);
  reset();
  r = await identifySong(clip, "audio/wav", { token: "k", shazam: runner({ error: "ClientError" }), fetchImpl: audd });
  eq("pick: shazam broke, AudD answers", [r.ok && r.via, r.ok && r.song.title, shazamCalls, auddCalls], ["audd", "Song", 1, 1]);
  reset();
  r = await identifySong(clip, "audio/wav", { token: undefined, shazam: runner({ error: "ClientError: 403" }), fetchImpl: audd });
  eq("pick: shazam broke, no AudD key", [r.ok, (r as any).kind, (r as any).detail, auddCalls], [false, "error", "ClientError: 403", 0]);
  reset();
  r = await identifySong(clip, "audio/wav", { token: "k", shazam: null, fetchImpl: audd });
  eq("pick: no helper, AudD answers", [r.ok && r.via, shazamCalls, auddCalls], ["audd", 0, 1]);
  reset();
  r = await identifySong(clip, "audio/wav", { token: undefined, shazam: null, fetchImpl: audd });
  eq("pick: nothing set up", [r.ok, (r as any).kind, auddCalls], [false, "no-key", 0]);
  reset();
  r = await identifySong(Buffer.alloc(100), "audio/wav", { token: "k", shazam: runner(hit), fetchImpl: audd });
  eq("pick: tiny clip goes nowhere", [(r as any).kind, shazamCalls, auddCalls], ["unreadable", 0, 0]);
  r = await identifySong(Buffer.alloc(MAX_SONG_BYTES + 1), "audio/wav", { token: "k", shazam: runner(hit), fetchImpl: audd });
  eq("pick: huge clip goes nowhere", [(r as any).kind, shazamCalls, auddCalls], ["unreadable", 0, 0]);
  eq("ready: key only", songServiceReady("k", null), true);
  eq("ready: helper only", songServiceReady(undefined, runner(hit)), true);
  eq("ready: blank key, no helper", songServiceReady("  ", null), false);

  // ---- what Noah says ----
  const kinds = ["no-match", "no-key", "bad-key", "limit", "unreadable", "network", "error"] as const;
  for (const kind of kinds) {
    const text = songReply({ ok: false, kind, detail: "boom" });
    eq(`reply ${kind}: not empty`, text.length > 20, true);
    eq(`reply ${kind}: no web address`, /https?:/.test(text), false);
  }
  eq("no-key reply says where the key goes", songReply({ ok: false, kind: "no-key", detail: "" }).includes("AUDD_API_TOKEN"), true);

  console.log(failed ? `${failed} song check(s) failed` : "all song checks passed");
  process.exit(failed ? 1 : 0);
})();
