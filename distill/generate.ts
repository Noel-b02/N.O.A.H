// Step 1 of distillation: collect the messages the student will learn from.
//
//   npx tsx distill/generate.ts            (resumes if interrupted)
//
// Inputs come from two places:
//  - your real messages from Noah's chat archives, for the jobs they'd
//    actually reach (skipping anything in the test set);
//  - batches written by a writer model (gemma4:12b by default), told to
//    imitate how you talk, across many topics and phrasings.
// Each case also gets its own situation (known facts, today's date, current
// voice/camera) so the student learns the job, not one fixed setup.
// No answers here — labelling is step 2 (label.ts).
//
// Output: distill/data/inputs.jsonl
import fs from "fs";
import path from "path";
import { PERSONAL_DETAIL_HINT_PATTERN, SETTINGS_TOPIC_PATTERN, SETTINGS_REQUEST_PATTERN, OBVIOUS_SEARCH_FOLLOWUP_PATTERN } from "../backgroundPrompts";
import { Case, JobName, VOICES, runModel } from "./jobs";

const WRITER = process.env.DISTILL_WRITER ?? "gemma4:12b";
const ROOT = path.join(__dirname, "..");
const DATA_DIR = path.join(__dirname, "data");
const OUT_FILE = path.join(DATA_DIR, "inputs.jsonl");
const DONE_FILE = path.join(DATA_DIR, "inputs.batches-done.json");

// Same as server.ts: what makes Noah treat a message as "remember this".
const EXPLICIT_REMEMBER_PATTERN = /\b(remember|memori[sz]e|make a note|note (that|down)|keep in mind that)\b/i;

// ---------- situations ----------

// Made-up known facts, so "already known" is learned in general rather
// than for one person's memory file.
const FACT_POOL: [string, unknown][] = [
  ["name", "Sam"], ["name", "Noel"], ["name", "Ciara"], ["age", 31], ["age", 24], ["birthday", "March 14th"], ["birthday", "January 3rd, 2002"],
  ["home_town", "Lisburn"], ["home_town", "Belfast"], ["location", "Derry"], ["city", "Glasgow"], ["employer", "Tesco"], ["employer", "Kainos"],
  ["job_title", "electrician"], ["job_title", "Software Development Engineer in Test (SDET)"], ["job", "nurse"], ["dog_name", "Milo"], ["dog_name", "Bart"],
  ["cat_name", "Cheesestring"], ["cat_name", "Luna"], ["sister_name", "Amy"], ["brother_name", "Jack"], ["mother_name", "Samantha"], ["mum_name", "Ruth"],
  ["partner_name", "Zara"], ["girlfriend_name", "Zara"], ["wife_name", "Emma"], ["allergy", "peanuts"], ["diet", "vegetarian"], ["dietary_needs", "gluten free"],
  ["hobby", "3D printing"], ["hobbies", "F1 and gaming"], ["favourite_team", "Liverpool"], ["car", "2015 Ford Focus"], ["drink_preference", "green tea"],
  ["units_preference", "metric"], ["son_name", "Oscar"], ["daughter_name", "Ella"], ["best_friend", "Josh"], ["gym_days", "Monday and Thursday"],
];
let seed = 12345;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const pick = <T>(xs: T[]): T => xs[Math.floor(rand() * xs.length)];
const shuffle = <T>(xs: T[]): T[] => xs.map(x => [rand(), x] as const).sort((a, b) => a[0] - b[0]).map(x => x[1]);

function randomFacts(): Record<string, unknown> {
  const n = Math.floor(rand() * 6); // 0–5 known facts
  const out: Record<string, unknown> = {};
  for (const [k, v] of shuffle(FACT_POOL)) { if (Object.keys(out).length >= n) break; if (!(k in out)) out[k] = v; }
  return out;
}
function randomToday(): string {
  const start = Date.UTC(2026, 0, 1), end = Date.UTC(2027, 11, 31);
  return new Date(start + rand() * (end - start)).toISOString().slice(0, 10);
}
function randomState() {
  return { voice: rand() < 0.4 ? "am_michael,am_adam" : pick(VOICES), speed: pick([0.8, 0.9, 1, 1, 1, 1.1, 1.2, 1.5]), cameraOn: rand() < 0.4 };
}
function withSituation(c: Case): Case {
  if (c.job === "memory" || c.job === "memoryExplicit") return { ...c, facts: randomFacts(), today: randomToday() };
  if (c.job === "settings") return { ...c, state: randomState() };
  return c;
}

// ---------- writer prompts ----------

const MODELS_TO_COMPARE = ["qwen3.5:4b", "qwen3.5:9b", "gemma4:12b", "llama3.1:8b", "mistral:7b", "phi4", "qwen3.8:27b", "the 4b", "the 9b", "gemma", "qwen"];

interface Recipe { id: string; job: JobName | "followupSet"; count: number; ask: string; angles: string[] }

const RECIPES: Recipe[] = [
  { id: "memory-pos", job: "memory", count: 480, ask: "each mention a lasting personal fact about the user themselves — often casually, in the middle of a request, question or story (e.g. \"my sister Amy's visiting so can you recommend a restaurant\"). Use first-person wording like my / I'm / I've / I work / I live / I have.",
    angles: ["family members' names", "partners and friends", "pets", "their job, employer or studies", "where they live or moved to", "birthdays and ages of family", "allergies, diets and health conditions", "hobbies, sports and regular activities", "strong preferences and dislikes", "cars, bikes and things they own", "football/F1/sport teams they support", "kids, nephews and nieces", "languages they speak or are learning", "routines like gym days or shift patterns"] },
  { id: "memory-neg", job: "memory", count: 480, ask: "each talk about the user's own life using first-person words (my / I'm / I've / I had / our) but contain NO lasting personal fact worth remembering long-term: passing moods and states, what they're doing or eating right now, today's or this week's plans, a current problem, opinions about the current conversation, or a question.",
    angles: ["tiredness and moods", "what they're doing right now", "plans for tonight or the weekend", "a tech problem they have right now", "reacting to Noah's last answer", "testing Noah's features", "food they're eating now", "weather and commuting today", "shopping they're thinking about", "a game they're playing tonight", "asking for help with a task"] },
  { id: "memory-tricky", job: "memory", count: 220, ask: "are tricky borderline cases for deciding whether there's a lasting personal fact to remember: facts that are past and no longer true (\"I used to live in Derry\"), facts about public figures or celebrities, hypotheticals (\"if I had a dog I'd call it Rex\"), jokes and sarcasm, a passing event that also reveals a lasting fact, vague mentions without the actual detail (\"my sister's coming over\"), and things about other people's lives.",
    angles: ["past facts", "celebrities and public figures", "hypotheticals and wishes", "jokes and sarcasm", "passing event + hidden lasting fact", "vague mentions with no name or detail", "friends' and colleagues' lives"] },
  { id: "memory-explicit", job: "memoryExplicit", count: 380, ask: "each explicitly ask Noah to remember or note something. Use wording containing one of: \"remember\", \"make a note\", \"note that\", \"note down\", \"keep in mind that\", \"memorise\". Mix facts, preferences, appointments and plans with relative days (\"on Tuesday\", \"next week\", \"tomorrow\", \"the 14th\"), numbers, locations and reminders. A few should be empty or unclear (\"remember that\", \"can you remember stuff?\").",
    angles: ["family and friends", "appointments and plans", "preferences", "numbers and codes (not passwords)", "places and directions", "reminders to buy or do things", "facts about pets", "work details", "unclear or empty requests"] },
  { id: "settings-pos", job: "settings", count: 620, ask: "each ask Noah to change one of HIS OWN settings: his voice (by name like Emma, George, Michael, Heart, or by description like British female / American male / deeper / back to default), his speaking speed (faster, slower, an exact number like 1.3, or back to normal), the face recognition camera/webcam (on/off), which microphone he listens on (headset, Seiren, webcam mic, default), which speakers/headphones he plays through, whether the user can interrupt him by talking, how easy he is to interrupt, and whether replies are read out loud always / never / only after using the mic. Some messages should ask for two changes at once.",
    angles: ["voice by name", "voice by accent or gender", "voice back to default", "speed relative", "exact speed number", "speed reset", "camera on", "camera off", "microphone choice", "speaker or headphones choice", "allow or stop interrupting", "interrupt sensitivity", "spoken replies always/never/mic only", "two changes at once"] },
  { id: "settings-neg", job: "settings", count: 380, ask: "each mention voices, accents, speed, cameras, webcams, mics, microphones, speakers, headphones, headsets, interrupting, muting or reading out loud — AND use a request word like can you / could you / please / make / use / change / turn / play / send / set — but are NOT asking to change Noah's own settings: questions about his current settings, compliments, shopping or recommendations for devices, tech support for the user's own devices, other tasks (make an image, a 3D model, search the web, play music), and talk about other people's voices.",
    angles: ["questions about current settings", "compliments", "buying devices", "fixing the user's own device", "image or 3D model requests", "web searches about devices", "music and media", "voice notes and messages to people", "other people's voices and accents"] },
  { id: "followup", job: "followupSet", count: 170, ask: "", angles: ["sport results", "game release dates", "film and TV", "prices of tech", "local news in Northern Ireland", "world news", "weather", "science and space", "population and geography", "game guides and walkthroughs", "celebrities", "business and companies", "health news", "music and concerts", "politics", "travel and transport"] },
  { id: "headlines-followup", job: "followupSet", count: 30, ask: "", angles: ["today's news headlines"] },
  { id: "search-query", job: "searchQuery", count: 560, ask: "each ask something that needs a current web search — news, sport results, release dates, prices, weather, opening hours, local info, game guides, populations, specs, who-won questions. Many should include filler, chit-chat, a preamble or a correction before the actual question (\"sorry I meant...\", \"ok so the thing I wanted to ask...\", \"Hey Noah, I gave you internet access, so...\").",
    angles: ["sport", "games", "tech prices", "Northern Ireland and UK local info", "world news", "entertainment", "science", "travel", "food and restaurants", "with long preamble", "with a correction or misspelling"] },
  { id: "compare", job: "compare", count: 260, ask: `each ask Noah to compare two local AI models on a question or task, naming models like ${MODELS_TO_COMPARE.join(", ")}. Vary the phrasing a lot: "compare X and Y on: ...", "which is better at ..., X or Y? Ask them: ...", "ask both X and Y to ...", "can you compare X vs Y at ...". Vary the task: maths, coding, writing, facts, riddles, translation, summaries, advice.`,
    angles: ["maths", "coding", "writing and poems", "facts and trivia", "riddles", "translation", "summaries", "advice"] },
];

function realExamples(real: string[], n = 8): string {
  return shuffle(real.filter(m => m.length > 12 && m.length < 140)).slice(0, n).map(m => `- ${m}`).join("\n");
}

function writerPrompt(r: Recipe, angle: string, real: string[], n: number): string {
  const style = `The user lives in Northern Ireland and talks to Noah, their personal AI assistant on their PC, by typing or by voice (voice messages get transcribed, so some are lowercase, run-on, missing punctuation, or have small transcription mistakes). They sometimes start with "Hey Noah" or "Noah,". Here are real examples of how they talk:\n${realExamples(real)}`;
  if (r.job === "followupSet") {
    const isHeadlines = angle === "today's news headlines";
    return `${style}

Write ${n} different scenarios where the user ${isHeadlines ? "asks for today's news headlines" : `asks Noah a question that needs a web search, about: ${angle}`}, and Noah answers from the search results. For each, give:
- "question": the user's question${isHeadlines ? " asking for today's headlines (vary the wording)" : ""}
- "query": a short web search query for it${isHeadlines ? " (use \"today's headlines\")" : ""}
- "followups": 3 next messages that continue the SAME topic${isHeadlines ? " (asking about one of the stories, e.g. \"dig deeper into the strike\")" : " (asking about details, people involved, what happened next, using words like it/he/they/that)"} — do NOT ask for links, sources, websites or "tell me more"
- "unrelated": 3 next messages that start a DIFFERENT subject (chit-chat, a different question, a task, a different search)
Reply with a JSON array of objects only, no other text.`;
  }
  return `${style}

Write ${n} different messages the user might send that ${r.ask}
Focus for this batch: ${angle}.
Make them varied in length, wording and topic. Don't number them.
Reply with a JSON array of strings only, no other text.`;
}

// ---------- helpers ----------

const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();

function passesNoahFilter(c: Case): boolean {
  switch (c.job) {
    case "memory": return PERSONAL_DETAIL_HINT_PATTERN.test(c.message);
    case "memoryExplicit": return EXPLICIT_REMEMBER_PATTERN.test(c.message);
    case "settings": return SETTINGS_TOPIC_PATTERN.test(c.message) && SETTINGS_REQUEST_PATTERN.test(c.message);
    case "followup": return !OBVIOUS_SEARCH_FOLLOWUP_PATTERN.test(c.message);
    default: return true;
  }
}

function parseArray(raw: string): any[] {
  const text = raw.replace(/```(json)?/g, "");
  const start = text.indexOf("["), end = text.lastIndexOf("]");
  if (start < 0 || end <= start) return [];
  try { const v = JSON.parse(text.slice(start, end + 1)); return Array.isArray(v) ? v : []; } catch { return []; }
}

function readRealMessages(): string[] {
  const dir = path.join(ROOT, "memories", "history", "archive");
  const seen = new Set<string>();
  for (const f of fs.readdirSync(dir)) {
    try {
      const s = JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
      for (const m of s.messages ?? []) if (typeof m === "string" && m.startsWith("User")) seen.add(m.replace(/^User[^:]*:\s*/, "").trim().replace(/\s+/g, " "));
    } catch { /* skip unreadable archive */ }
  }
  return [...seen].filter(m => m.length > 1 && m.length < 400 && !m.startsWith("{"));
}

// ---------- main ----------

async function main() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const evalCases: Case[] = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "eval.json"), "utf8"));
  const blocked = new Set(evalCases.map(c => norm(c.message)));   // never train on a test message
  const seen = new Set<string>();
  const done: Record<string, number> = fs.existsSync(DONE_FILE) ? JSON.parse(fs.readFileSync(DONE_FILE, "utf8")) : {};
  const counts: Record<string, number> = {};

  if (fs.existsSync(OUT_FILE)) {
    for (const line of fs.readFileSync(OUT_FILE, "utf8").split("\n").filter(Boolean)) {
      const c = JSON.parse(line); seen.add(c.job + "|" + norm(c.message) + "|" + norm(c.topic ?? "")); counts[c.recipe] = (counts[c.recipe] ?? 0) + 1;
    }
  }
  const out = fs.createWriteStream(OUT_FILE, { flags: "a" });
  const add = (c: Case & { recipe: string; source: string }): boolean => {
    const key = c.job + "|" + norm(c.message) + "|" + norm(c.topic ?? "");
    if (!c.message || c.message.length > 400 || blocked.has(norm(c.message)) || seen.has(key) || !passesNoahFilter(c)) return false;
    seen.add(key);
    out.write(JSON.stringify(withSituation(c)) + "\n");
    counts[c.recipe] = (counts[c.recipe] ?? 0) + 1;
    return true;
  };

  const real = readRealMessages();
  if (!done["real"]) {
    let n = 0;
    for (const m of real) {
      for (const job of ["memory", "memoryExplicit", "settings"] as JobName[]) {
        if (job === "memory" && EXPLICIT_REMEMBER_PATTERN.test(m)) continue;
        if (add({ job, message: m, recipe: `real-${job}`, source: "real" })) n++;
      }
    }
    done["real"] = 1; fs.writeFileSync(DONE_FILE, JSON.stringify(done));
    console.log(`real messages: ${real.length} read, ${n} usable cases`);
  }

  for (const r of RECIPES) {
    const perBatch = r.job === "followupSet" ? 5 : 15;
    let batch = done[r.id] ?? 0, failures = 0;
    const target = r.job === "followupSet" ? r.count * 6 : r.count;  // each scenario = 6 follow-up cases
    while ((counts[r.id] ?? 0) < target && failures < 8) {
      const angle = r.angles[batch % r.angles.length];
      let items: any[] = [];
      try {
        const res = await runModel(WRITER, writerPrompt(r, angle, real, perBatch), 3000, 1.0, false, 180000);
        items = parseArray(res.text);
      } catch (err: any) { console.warn(`  ${r.id}: writer call failed: ${err.message}`); }
      let added = 0;
      for (const it of items) {
        if (r.job === "followupSet") {
          if (!it || typeof it.question !== "string") continue;
          const query = typeof it.query === "string" ? it.query : it.question;
          const topic = r.id === "headlines-followup"
            ? `The user asked for today's news headlines (${JSON.stringify(it.question)}).`
            : `The user asked ${JSON.stringify(it.question)}; the web search was for "${query.replace(/"/g, "")}".`;
          for (const m of Array.isArray(it.followups) ? it.followups : []) if (typeof m === "string" && add({ job: "followup", topic, message: m.trim(), recipe: r.id, source: "generated", note: "expect FOLLOWUP" })) added++;
          for (const m of Array.isArray(it.unrelated) ? it.unrelated : []) if (typeof m === "string" && add({ job: "followup", topic, message: m.trim(), recipe: r.id, source: "generated", note: "expect NEW" })) added++;
          if (r.id !== "headlines-followup" && add({ job: "searchQuery", message: it.question.trim(), recipe: "search-query", source: "generated" })) added++;
        } else if (typeof it === "string") {
          if (add({ job: r.job as JobName, message: it.trim(), recipe: r.id, source: "generated" })) added++;
        }
      }
      batch++; done[r.id] = batch; fs.writeFileSync(DONE_FILE, JSON.stringify(done));
      failures = added === 0 ? failures + 1 : 0;
      process.stdout.write(`\r${r.id}: ${counts[r.id] ?? 0}/${target} (batch ${batch}, +${added})        `);
    }
    console.log(`\n${r.id}: done with ${counts[r.id] ?? 0}${failures >= 8 ? " (stopped: writer kept producing nothing new)" : ""}`);
  }
  out.end();

  const byJob: Record<string, number> = {};
  for (const line of fs.readFileSync(OUT_FILE, "utf8").split("\n").filter(Boolean)) { const c = JSON.parse(line); byJob[c.job] = (byJob[c.job] ?? 0) + 1; }
  console.log("\ntotal inputs by job:", byJob);
}

main().catch(err => { console.error(err); process.exit(1); });
