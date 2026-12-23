import express from 'express';
import * as fs from 'fs';
import { execFileSync, execFile, spawn, ChildProcess } from 'child_process';
import path from 'path';
import * as os from 'os';
import dotenv from 'dotenv';
import { randomUUID, randomBytes, scryptSync, timingSafeEqual } from 'crypto';
import { Readable } from 'stream';
import { startTelegramBot } from './telegram';
import { toolsBusy } from './activity';
import { startMcpServers, stopMcpServers, getMcpToolsDescription, getMcpToolSummary, callMcpTool, hasMcpTools } from './mcp';
import { webSearch, WebSearchResult } from './search';
import { getWeatherReport, placeFromMessage } from './weather';
import { callOllamaModel, setResidentModels, keepAliveFor } from './ollama';
import { parseSystemCommand, needsConfirm, confirmQuestion, runSystemCommand, SystemCommand } from "./systemControls";
import { buildReport } from './netAudit';
import { checkInstalled, createGlobe, ensureKeysFile, globeDir, keyStatus, openKeysFile } from './globe';
import { createMailDesk, findInboxes, parseMailRequest } from "./mail";
import { isLoopbackHost, traceMiddleware, currentTrace, traceFields, setTraceIntent, withPurpose, noteModelCall, tracePhase, installFetchRecorder } from "./trace";
import { IMAGE_TEXT_RULE, firstLookPrompt, parseFirstLook, unusablePictureReply, lookLine, FirstLook } from "./imageLook";
import { PERSONAL_DETAIL_HINT_PATTERN, SETTINGS_TOPIC_PATTERN, SETTINGS_REQUEST_PATTERN, OBVIOUS_SEARCH_FOLLOWUP_PATTERN, describeVoice, memoryFactPrompt, settingsPrompt, searchFollowupPrompt, searchQueryPrompt, compareQuestionPrompt, routePrompt, modificationIntentPrompt, intentPrompt, lessonPrompt, correctionCheckPrompt, recallSubjectPrompt, recallFilterPrompt, parseIntent, recallTopicPrompt, generationSubjectPrompt, claimPrompt, parseClaim, Intent } from "./backgroundPrompts";
import { previewAgentPlan, runAgent, getAgentProgress } from './agent';
import { runResearch, extractResearchTopic, RESEARCH_TRIGGER_PATTERN, readReport, reportPage, titleOf } from './research';
import { SONG_TRIGGER_PATTERN, SONG_LISTEN_REPLY, SONG_TELEGRAM_REPLY, identifySong, shazamHelper, songServiceReady, songReply } from './songs';
import { runPreflight, startupNotice, startupResults, logText, appendLog, summaryLine, problemsOf, PreflightConfig } from './preflight';
import { agentModeNote, dropStrayGenerationOffer, repeatsPrevious, lastAssistantLine, notAgainNote, NOTHING_NEW_REPLY,
  isSearchPromise, withoutSearchPromises, ALREADY_SEARCHED_NOTE, searchFallbackReply, isSearchProgressQuestion, searchProgressReply,
  claimSentences, claimBacked, withoutFalseClaim, ClaimKind, Ran } from './chatReplies';
import { lessonStore, lessonLine } from './lessons';
import { writeFileSafely, backupJson, loadJsonSafely, clipForRecall } from './storage';
import { createRecall } from './recall';
import { runModelTool, parseModelCommand, describeModel, modelWords, swapReferentForIt, lookPrompt, cleanLook, isBodyTarget, replaceEditOffer, WHICH_HALF_QUESTION, answerToWhichHalf, HOLE_QUESTION, answerToHoleSize, ADD_QUESTION, ROUND_QUESTION, answerToAddSize, answerToRoundSize, pointedAtPart, pointsAtAPart, opsForSelection, ModelSelection, readPickWording, PART_EDIT_NAMES, looksLikeEdit, sizeText, safeModelName, nextCopyName, sizePrompt, checkSizeAnswer, ObjectSize, MODEL_EXTENSIONS, MeshInfo, ToolOp } from './modelEdit';

dotenv.config();

const app = express();
const PORT = Number(process.env.PORT) || 3000;

// Default express.json() body limit is 100kb — far too small for a
// base64-encoded photo or document attachment (which also inflates ~33%
// over the raw file size), so this needs raising explicitly.
installFetchRecorder();   // notes each call a chat request makes, for the "what I did" card and the outside-host log
// Noah only listens on this PC, but a web page can point its own host name at 127.0.0.1 and then read the
// answers as its own ("DNS rebinding"). So a request must also be addressed to this PC by name.
app.use((req, res, next) => {
  const host = (req.headers.host ?? "").replace(/:\d+$/, "");
  if (isLoopbackHost(host)) return next();
  res.status(403).type("text/plain").send("Noah only answers on this PC (use http://localhost).");
});
app.use(express.json({ limit: "40mb" }));
app.use(express.static(path.join(__dirname, 'public')));

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434/api/generate";
// Speech, camera and search listen on 127.0.0.1 only. An .env that says
// "localhost" would try ::1 first and waste time on every call.
const ipv4 = (url: string) => url.replace("//localhost", "//127.0.0.1");
const SPEECH_SERVICE_URL = ipv4(process.env.SPEECH_SERVICE_URL ?? "http://localhost:5001");
const VISION_SERVICE_URL = ipv4(process.env.VISION_SERVICE_URL ?? "http://localhost:5002");

// noah:4b is qwen3.5:4b fine-tuned on Noah's background jobs (memory,
// settings, search follow-up/query, compare extraction — see distill/), which
// it gets right far more often than the stock model, while chatting the same.
// It isn't on the Ollama registry, so on a PC that hasn't built it this falls
// back to the stock model.
function pickChatModel(): string {
  if (process.env.OLLAMA_CHAT_MODEL) return process.env.OLLAMA_CHAT_MODEL;
  try {
    const list = execFileSync("ollama", ["list"], { stdio: "pipe", timeout: 10000 }).toString();
    if (/^noah:4b\s/m.test(list)) return "noah:4b";
    console.log("noah:4b isn't installed — using qwen3.5:4b for chat (see distill/Modelfile to build it).");
  } catch {
    console.log("Couldn't check for noah:4b (is Ollama running?) — using qwen3.5:4b for chat.");
  }
  return "qwen3.5:4b";
}
const CHAT_MODEL = pickChatModel();
const CODE_MODEL = process.env.OLLAMA_CODE_MODEL ?? "qwen3.5:9b";
setResidentModels([CHAT_MODEL, CODE_MODEL]);
// Only needed for document Q&A (see extractDocumentText/chunkText below) —
// chat itself works fine without this model ever being pulled.
const EMBEDDING_MODEL = process.env.OLLAMA_EMBEDDING_MODEL ?? "nomic-embed-text";
const EMBEDDINGS_URL = OLLAMA_URL.replace(/\/api\/generate$/, "/api/embeddings");

const SEARXNG_URL = ipv4(process.env.SEARXNG_URL ?? "http://localhost:8888");
const FUSION_BRIDGE_URL = process.env.FUSION_BRIDGE_URL ?? "http://localhost:9000";

// Bambu Studio CLI (slicing) — see PRINTER_SETUP.md. Profile paths are left
// blank rather than guessed: where Bambu Studio stores its bundled system
// profiles varies and hasn't been confirmed against a real install yet.
const BAMBU_STUDIO_EXE = process.env.BAMBU_STUDIO_EXE ?? "C:\\Program Files\\Bambu Studio\\bambu-studio.exe";
const BAMBU_MACHINE_PROFILE = process.env.BAMBU_MACHINE_PROFILE ?? "";
const BAMBU_PROCESS_PROFILE = process.env.BAMBU_PROCESS_PROFILE ?? "";
const BAMBU_FILAMENT_PROFILE = process.env.BAMBU_FILAMENT_PROFILE ?? "";

const IMAGE23D_DIR = path.join(__dirname, "image23d");
const IMAGE23D_TMP_DIR = path.join(IMAGE23D_DIR, "tmp");
// Image-to-3D uses Tencent's Hunyuan3D-2, which isn't part of this repo: its
// licence doesn't allow sharing it everywhere, so people who may use it
// download it into this folder (HUNYUAN3D_SETUP.md). Everything else here
// works without it. Needs ~6GB VRAM in shape-only mode, so it runs
// exclusively (Ollama unloaded, speech service stopped).
const HUNYUAN3D_DIR = path.join(IMAGE23D_DIR, "Hunyuan3D-2");
const has3DModel = () => fs.existsSync(path.join(HUNYUAN3D_DIR, "hy3dgen"));
const NO_3D_REPLY = "I can't make a 3D model of a real subject: that part isn't installed. It's left out because of its licence, and HUNYUAN3D_SETUP.md explains. I can still build simple shapes in Fusion 360.";
// One Python environment for all the image work (IMAGE_SETUP.md). Older
// installs have it inside the Hunyuan3D-2 folder, and it's still found there.
const IMAGE_PYTHON = [path.join(IMAGE23D_DIR, "venv"), path.join(HUNYUAN3D_DIR, "venv")]
  .map(venv => path.join(venv, "Scripts", "python.exe"))
  .find(p => fs.existsSync(p)) ?? path.join(IMAGE23D_DIR, "venv", "Scripts", "python.exe");
const SHAPE_SCRIPT = path.join(IMAGE23D_DIR, "run_shape_only.py");
const MULTIVIEW_SCRIPT = path.join(IMAGE23D_DIR, "run_multiview.py");
const TEXTURE_SCRIPT = path.join(IMAGE23D_DIR, "run_texture_paint.py");
const NOVEL_VIEW_SCRIPT = path.join(IMAGE23D_DIR, "generate_novel_views.py");
// SDXL + ControlNet-openpose, confirmed
// live to peak at ~8GB VRAM and ~16-25s per generation with
// enable_model_cpu_offload(), well within the same budget. See
// IMAGE_GEN_ROADMAP.md for why SDXL was chosen over the initially-planned
// Z-Image-Turbo (which didn't fit this card at usable speed).
const POSE_SEED_SCRIPT = path.join(IMAGE23D_DIR, "generate_pose_seed.py");
// rtmlib (CPU-only pose estimation) — see IMAGE_GEN_ROADMAP.md's custom-pose-reference
// section.
const SKELETON_SCRIPT = path.join(IMAGE23D_DIR, "extract_pose_skeleton.py");
// Plain SDXL text-to-image, no ControlNet — same venv/model as
// POSE_SEED_SCRIPT, just without the pose-conditioning machinery.
const IMAGE_GEN_SCRIPT = path.join(IMAGE23D_DIR, "generate_image.py");
// SDXL img2img restyling of an attached photo — same base model/venv as
// IMAGE_GEN_SCRIPT, just a different pipeline wrapper class, so this needed
// zero new model download.
const IMAGE_EDIT_SCRIPT = path.join(IMAGE23D_DIR, "edit_image.py");

// Lives under public/ so express.static() serves the .glb files directly —
// no separate file-serving endpoint needed. Kept distinct from
// IMAGE23D_TMP_DIR: that one gets wiped per-request, these are meant to
// stick around so the "view model" tab in the UI keeps working after the
// chat response that created it has scrolled by.
const MODELS_DIR = path.join(__dirname, "public", "generated-models");
// Leading dot deliberately — express.static() ignores dotfiles by default,
// so this internal bookkeeping (unlike the .glb files themselves) isn't
// directly fetchable over HTTP.
const MODELS_INDEX_FILE = path.join(MODELS_DIR, ".index.json");
// Cap on UNSAVED models specifically — anything explicitly saved via the
// UI is exempt, so this only prunes the rolling "recent, not saved" set.
const MAX_UNSAVED_MODELS = 20;

// Parallel registry for plain generated images (see the image-generation
// section of /api/chat) — same shape as the model registry above, kept as
// its own separate structure rather than a shared "asset registry", same
// posture as this codebase's mesh scripts being separate small files
// instead of one generalized script.
const IMAGES_DIR = path.join(__dirname, "public", "generated-images");
// Deep research reports (markdown), written by research.ts and shown at /reports/<name>.
const REPORTS_DIR = path.join(__dirname, "reports");
const IMAGES_INDEX_FILE = path.join(IMAGES_DIR, ".index.json");
const MAX_UNSAVED_IMAGES = 30;

const PERSONALITY_FILE = "personality.txt";
const MEMORY_FILE = "memories/memory.json";
const HISTORY_FILE = "memories/history/active.json";
const ARCHIVE_DIR = "memories/history/archive";
const MEMORY_BACKUPS = "memories/backups"; // earlier copies of memory.json; git-ignored
backupJson(MEMORY_FILE, MEMORY_BACKUPS);

const MONTH_NAMES = [
  "january", "february", "march", "april", "may", "june",
  "july", "august", "september", "october", "november", "december"
];

const ALLOWED_FILES = new Set([
  "personality.txt",
  "memories/memory.json",
  "public/index.html"
]);

type Modification =
  | {
      action: "replace_file";
      file: string;
      content: string;
    }
  | {
      action: "replace_text";
      file: string;
      match: string;
      replace: string;
    }
  | {
      action: "append_file";
      file: string;
      content: string;
    }
  | {
      action: "set_json_value";
      file: string;
      path: string;
      value: any;
    };

interface CommitInfo {
  title: string;
  body?: string;
  author?: string;
}

interface ArchivedSession {
  archivedAt: string; // ISO timestamp of when this session was archived
  reason: "startup" | "manual" | "new-day";
  messages: string[];
}

// State to track if we have a draft on a feature branch
let pendingFiles: string[] = [];
let activeDraftBranch: string | null = null;

// Capture active.json's last-modified time BEFORE loading it, so a leftover
// session from a previous run gets archived under the date it actually
// happened on, not today's date.
const previousSessionEndedAt = (() => {
  try {
    return fs.statSync(HISTORY_FILE).mtime;
  } catch {
    return new Date();
  }
})();

// Keeps the last retrieved archive context available for a few follow-up
// turns (e.g. "give me specifics", "quote it") so the model doesn't have to
// improvise from its own prior summary once the original recall query has
// scrolled out of isRecallQuery detection.
// Declared before archiveSession() is called below — that call reaches into
// these on startup whenever there's leftover history to archive, so they
// must already be initialized by the time it runs, not just by the time
// their own line is reached.
let stickyRecallContext = "";
let stickyRecallTurnsRemaining = 0;
const STICKY_RECALL_FOLLOWUP_TURNS = 3;

// Same idea, for web search: a follow-up like "give me the link to the sites
// you used" needs the same search results (with real URLs) that answered the
// original question, not just its own text summary from conversation history.
let stickySearchContext = "";
let stickySearchTurnsRemaining = 0;
// What that search was about (the user's question + the query used), so a
// later message can be checked against it — see isRelatedToLastSearch().
let stickySearchTopic = "";

// The sticky results used to be reused for ANY of the next 3 messages —
// seen live: "what did Glasgow City Council vote on this week?" right after
// a darts search was answered from the darts results ("my search results
// were limited to darts tournaments") instead of searching again. Never
// throws; if the check fails it errs on the side of a fresh answer.
async function isRelatedToLastSearch(message: string): Promise<boolean> {
  if (OBVIOUS_SEARCH_FOLLOWUP_PATTERN.test(message)) return true;
  const prompt = searchFollowupPrompt({ topic: stickySearchTopic, message });
  try {
    const raw = await callOllamaModel(prompt, 5, CHAT_MODEL, 20000, 0);
    const related = /FOLLOWUP/i.test(raw) && !/\bNEW\b/i.test(raw);
    console.log(`[search] Follow-up check: ${related ? "same topic — reusing results" : "new subject — dropping old results"} (model said ${JSON.stringify(raw.trim())})`);
    return related;
  } catch (err: any) {
    console.warn("[search] Follow-up check failed (treating as a new subject):", err.message);
    return false;
  }
}

// Same check for a recall answer: does "give me specifics" carry on from
// "what did we talk about yesterday?", or is "are all your services up?"
// something new? Without it, the 3 messages after any recall question all
// got the old conversation — seen live swallowing a status question.
let stickyRecallTopic = "";
async function isRelatedToLastRecall(message: string): Promise<boolean> {
  const prompt = searchFollowupPrompt({ topic: stickyRecallTopic, message, source: "looked through its earlier conversations with the user" });
  try {
    const raw = await callOllamaModel(prompt, 5, CHAT_MODEL, 20000, 0);
    const related = /FOLLOWUP/i.test(raw) && !/\bNEW\b/i.test(raw);
    console.log(`[recall] Follow-up check: ${related ? "same topic — reusing what was found" : "new subject"} (model said ${JSON.stringify(raw.trim())})`);
    return related;
  } catch (err: any) {
    console.warn("[recall] Follow-up check failed (treating as a new subject):", err.message);
    return false;
  }
}

interface PendingPrintJob {
  gcodePath: string;
  subject: string;
  estimatedTimeMin: number | null;
  estimatedFilamentG: number | null;
  createdAt: number;
  modelId?: string; // the model it was sliced from, so a different open model never confirms it
}
// Deliberately NOT decremented/cleared by an unrelated intervening message
// like the sticky-recall/search followups above are — a pending print
// should survive small talk and only clear on explicit confirm, explicit
// cancel, or PENDING_PRINT_EXPIRY_MS, since "reply print to start it"
// implies the user can reply whenever, not necessarily next turn.
// Declared before archiveSession() is called below, same reason as the
// sticky-recall/search vars above — confirmed directly: archiveSession's
// body reaches into this on any startup where there's real leftover
// conversation history to archive, not just when it's empty, so it must
// already be initialized by the time that call runs.
let pendingPrintJob: PendingPrintJob | null = null;
const PENDING_PRINT_EXPIRY_MS = 10 * 60 * 1000;

// A personal detail Noah noticed in conversation and asked "want me to
// remember that?" about (see suggestMemoryFact). Only one at a time; a yes
// saves it, a no or any unrelated message drops it.
interface PendingMemorySuggestion {
  key: string;
  value: string | number;
  phrase: string;   // "your sister's name is Amy" — used in the question and the confirmation
  createdAt: number;
}
let pendingMemorySuggestion: PendingMemorySuggestion | null = null;
const PENDING_MEMORY_EXPIRY_MS = 10 * 60 * 1000;
// key=value pairs the user said no to — not offered again this run.
const declinedMemorySuggestions = new Set<string>();

// Noah offered to benchmark these models ("Want me to run a quick test?");
// a "yes" next turn runs it. Never set at the same time as a memory
// suggestion, since both are answered with a bare "yes".
let pendingBenchmarkOffer: { models: string[]; createdAt: number } | null = null;
// Noah offered to make a picture or 3D model ("Want me to make a 3D model of
// a Spider-Man bust?") — kept so a "yes" really does it, like the benchmark
// offer above. `request` is that request worded the way the pipelines expect.
let pendingGenerationOffer: { request: string; createdAt: number } | null = null;

let conversationHistory: string[] = loadHistory();
// A restart in the middle of a conversation — tsx watch reloading after a
// code change, an approved self-modification, a crash — used to archive it
// and start Noah from a blank slate (6 times in one day, seen live: "try
// again" right after one got "I'll try again to generate the 3D model of
// Spider-Man", pulled from an old archive). If the conversation was active
// recently, carry on with it; a proper quit still archives it on the way
// out (shutdown() below), and an older leftover is archived as before.
const RESUME_CONVERSATION_WITHIN_MS = 30 * 60 * 1000;
if (conversationHistory.length > 0 && Date.now() - previousSessionEndedAt.getTime() < RESUME_CONVERSATION_WITHIN_MS) {
  console.log(`Continuing the current conversation (${conversationHistory.length} messages, last active ${previousSessionEndedAt.toLocaleTimeString()}) — restarted mid-conversation.`);
} else {
  archiveSession("startup", previousSessionEndedAt);
}

let requestInFlight = false;
let pendingCommit: CommitInfo | null = null;
// Surfaced on the HUD as MESH_GEN — withGpuExclusive() is the only thing
// that sets this, since that's the only class of work slow/disruptive
// enough (unloads Ollama/speech, can run for minutes) to be worth telling
// the user about explicitly rather than just reading GPU utilization.
let gpuExclusiveTaskRunning = false;

// --- The long job in progress (3D model, picture) ---
// Messages sent during one can't be answered (it holds requestInFlight and
// the chat model is unloaded), so they get this instead: what's being made,
// which step it's on, and how long similar jobs took (recorded in
// JOB_TIMINGS_PATH as each one finishes).
interface RunningJob {
  kind: string;        // timing bucket: "3D model", "3D model (shape only)", "picture", "photo restyle"
  what: string;        // 'a 3D model of "Spider-Man bust"'
  startedAt: number;
  step: string | null; // "painting the colours on"
  succeeded: boolean;
}
let runningJob: RunningJob | null = null;
const JOB_TIMINGS_PATH = path.join(__dirname, "logs", "job-timings.json");
const JOB_TIMINGS_KEPT = 5;

function loadJobTimings(): Record<string, number[]> {
  try { return JSON.parse(fs.readFileSync(JOB_TIMINGS_PATH, "utf-8")); } catch { return {}; }
}

// Ends when the response is sent, whichever way the pipeline returns (and
// any leftover is cleared when the next request starts, in case the page was
// closed mid-job). Only a finished job's time is kept — a failed one stops
// early and would skew it.
function startJob(res: express.Response, kind: string, what: string): void {
  const job: RunningJob = { kind, what, startedAt: Date.now(), step: null, succeeded: false };
  runningJob = job;
  res.once("finish", () => {
    if (runningJob === job) runningJob = null;
    if (!job.succeeded) return;
    const timings = loadJobTimings();
    timings[kind] = [...(timings[kind] ?? []), Date.now() - job.startedAt].slice(-JOB_TIMINGS_KEPT);
    try {
      fs.mkdirSync(path.dirname(JOB_TIMINGS_PATH), { recursive: true });
      fs.writeFileSync(JOB_TIMINGS_PATH, JSON.stringify(timings, null, 2));
    } catch (err: any) {
      console.warn("[job] Couldn't save job timings:", err.message);
    }
  });
}

function jobStep(step: string): void {
  tracePhase(step);
  if (runningJob) runningJob.step = step;
}

function jobSucceeded(): void {
  if (runningJob) runningJob.succeeded = true;
}

const minutesText = (ms: number) => {
  const m = Math.round(ms / 60000);
  return m <= 1 ? "about a minute" : `${m} minutes`;
};

function jobStatusReply(job: RunningJob): string {
  const elapsed = Date.now() - job.startedAt;
  let reply = `I'm still making ${job.what} — ${job.step ?? "getting started"}, ${minutesText(elapsed)} in.`;
  const past = [...(loadJobTimings()[job.kind] ?? [])].sort((a, b) => a - b);
  if (past.length > 0) {
    const typical = past[Math.floor(past.length / 2)];
    const left = typical - elapsed;
    reply += left > 90000
      ? ` ${past.length === 1 ? "The last one" : "These usually"} took about ${minutesText(typical)}, so roughly ${minutesText(left)} more.`
      : ` It should be nearly done — ${past.length === 1 ? "the last one" : "these usually"} took about ${minutesText(typical)}.`;
  } else {
    reply += " I haven't timed one of these before, so I can't say how much longer yet.";
  }
  return reply + " I can't answer anything else until it's finished.";
}

function loadHistory(): string[] {
  try {
    const { data } = loadJsonSafely(HISTORY_FILE);
    return Array.isArray(data) ? data : [];
  } catch (err: any) {
    console.error("Failed to load the current conversation:", err.message);
    return [];
  }
}

// Creates memories/history/ on demand — needed for a fresh clone, where
// nothing under memories/ is tracked in git (it's all personal data) and so
// the directory itself doesn't exist until something is actually saved.
function saveHistory(): void {
  writeFileSafely(HISTORY_FILE, JSON.stringify(conversationHistory, null, 2));
}

// Noah can stay running for days. Recall goes by each session's date, so when
// the day has changed and nothing was said for a while, the earlier talk is
// filed under the day it happened and a new session starts (as a restart does).
function startNewSessionIfNewDay(): void {
  if (conversationHistory.length === 0) return;
  let last: Date;
  try {
    last = fs.statSync(HISTORY_FILE).mtime;
  } catch {
    return;
  }
  if (Date.now() - last.getTime() < RESUME_CONVERSATION_WITHIN_MS || last.toDateString() === new Date().toDateString()) return;
  archiveSession("new-day", last);
}

// Finds the next available session number for a given YYYY-MM-DD, so multiple
// sessions on the same day get date_1.json, date_2.json, etc.
function nextSessionNumberForDate(dateStr: string): number {
  const pattern = new RegExp(`^${dateStr}_(\\d+)\\.json$`);
  let max = 0;
  for (const file of listArchiveFiles()) {
    const match = path.basename(file).match(pattern);
    if (match) {
      const n = parseInt(match[1], 10);
      if (n > max) max = n;
    }
  }
  return max + 1;
}

// toISOString() always renders in UTC, which reads an hour off from wall-clock
// time during BST — this renders the same instant using local date/time parts
// plus the local UTC offset instead, so timestamps match what the clock said
// at the time while still round-tripping correctly through `new Date(...)`.
function toLocalISOString(date: Date): string {
  const pad = (n: number, len = 2) => String(n).padStart(len, "0");
  const offsetMin = -date.getTimezoneOffset();
  const sign = offsetMin >= 0 ? "+" : "-";
  const offH = pad(Math.floor(Math.abs(offsetMin) / 60));
  const offM = pad(Math.abs(offsetMin) % 60);
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}.${pad(date.getMilliseconds(), 3)}` +
    `${sign}${offH}:${offM}`
  );
}

// Archives whatever is currently in conversationHistory to its own dated
// file under ARCHIVE_DIR, then clears active.json for a fresh session.
// `archivedAt` lets the caller attribute the session to when it actually
// happened (e.g. active.json's last-modified time) rather than "now".
function archiveSession(reason: "startup" | "manual" | "new-day", archivedAt: Date = new Date()): string | null {
  if (conversationHistory.length === 0) return null;

  fs.mkdirSync(ARCHIVE_DIR, { recursive: true });

  const dateStr = `${archivedAt.getFullYear()}-${String(archivedAt.getMonth() + 1).padStart(2, "0")}-${String(archivedAt.getDate()).padStart(2, "0")}`; // local YYYY-MM-DD
  const sessionNumber = nextSessionNumberForDate(dateStr);
  const archivePath = path.join(ARCHIVE_DIR, `${dateStr}_${sessionNumber}.json`);

  const session: ArchivedSession = {
    archivedAt: toLocalISOString(archivedAt),
    reason,
    messages: conversationHistory
  };

  writeFileSafely(archivePath, JSON.stringify(session, null, 2));

  conversationHistory = [];
  saveHistory();

  stickyRecallContext = "";
  stickyRecallTurnsRemaining = 0;
  stickySearchContext = "";
  stickySearchTurnsRemaining = 0;
  stickySearchTopic = "";
  pendingPrintJob = null;

  console.log(`Archived session (${reason}) -> ${archivePath}`);
  return archivePath;
}

function listArchiveFiles(): string[] {
  try {
    return fs.readdirSync(ARCHIVE_DIR)
      .filter(f => f.endsWith(".json"))
      .map(f => path.join(ARCHIVE_DIR, f));
  } catch {
    return [];
  }
}

function loadArchive(filePath: string): ArchivedSession | null {
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf8"));
  } catch {
    return null;
  }
}

function extractXmlTag(block: string, tag: string): string {
  const match = block.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`, "i"));
  if (!match) return "";
  const cdataMatch = match[1].match(/^<!\[CDATA\[([\s\S]*?)\]\]>$/);
  const raw = cdataMatch ? cdataMatch[1] : match[1];
  return raw
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#0?39;/g, "'")
    .replace(/<\/?[^>]+>/g, "")
    .trim();
}

async function fetchRssHeadlines(feedUrl: string, limit = 5): Promise<WebSearchResult[]> {
  try {
    const res = await fetch(feedUrl);
    if (!res.ok) {
      console.error("RSS fetch failed:", feedUrl, res.status);
      return [];
    }

    const xml = await res.text();
    const items: WebSearchResult[] = [];
    const itemPattern = /<item>([\s\S]*?)<\/item>/g;
    let match;

    while ((match = itemPattern.exec(xml)) !== null && items.length < limit) {
      const block = match[1];
      const title = extractXmlTag(block, "title");
      const url = extractXmlTag(block, "link");
      const description = extractXmlTag(block, "description");
      if (title) items.push({ title, description, url });
    }

    return items;
  } catch (err) {
    console.error("RSS fetch error:", feedUrl, err);
    return [];
  }
}

// "Give me today's headlines" is a fundamentally different task from a
// factual lookup like "who won the world cup" — it's not searching FOR
// anything specific, so a plain web search just surfaces static homepages
// (which rank highest for a bare term like "headlines"). SearXNG's news
// category plus a day-range filter routes through actual news-aggregator
// engines and returns real, dated, current articles instead.
//
// In practice, of SearXNG's ~17 configured news engines, only "reuters" is
// consistently working right now — the rest are either broken by upstream
// site changes (e.g. bing_news.py has an unfixed parser bug) or actively
// blocked by CAPTCHA/rate-limiting (startpage, duckduckgo, brave), which is
// a permanent cat-and-mouse reality of scraping-based search, not something
// that stays fixed once patched. BBC's own RSS feed is added directly as a
// second reliable, real source — no scraping, no CAPTCHA risk, no API key —
// so headlines aren't reliant on a single outlet. Skipped for topic-specific
// searches, since BBC's general front page wouldn't be relevant to those.
async function fetchTodaysHeadlines(topic?: string): Promise<WebSearchResult[]> {
  const searxResults = await webSearch(topic?.trim() || "news", { categories: "news", timeRange: "day" });
  if (topic?.trim()) return searxResults;

  const rssResults = await fetchRssHeadlines("http://feeds.bbci.co.uk/news/rss.xml", 5);
  return [...searxResults, ...rssResults];
}

function findArchivesByDate(targetDate: Date): ArchivedSession[] {
  const matches: ArchivedSession[] = [];
  for (const file of listArchiveFiles()) {
    const session = loadArchive(file);
    if (!session) continue;
    const sessionDate = new Date(session.archivedAt);
    if (
      sessionDate.getFullYear() === targetDate.getFullYear() &&
      sessionDate.getMonth() === targetDate.getMonth() &&
      sessionDate.getDate() === targetDate.getDate()
    ) {
      matches.push(session);
    }
  }
  return matches;
}

function searchArchivesByKeyword(keyword: string): { date: string; line: string }[] {
  const results: { date: string; line: string }[] = [];
  // From the start of a word, so "Amy" doesn't match "alamy.com" (seen
  // live: an old image link turned into "yes, you mentioned Amy"), while
  // "pineapple" still finds "pineapples".
  const wordStart = new RegExp(`(?<![\\p{L}\\p{N}])${keyword.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`, "iu");
  for (const file of listArchiveFiles()) {
    const session = loadArchive(file);
    if (!session) continue;
    for (const line of session.messages) {
      if (wordStart.test(line)) {
        results.push({ date: session.archivedAt, line });
      }
    }
  }
  return results;
}

// Old assistant replies from before the recall feature worked ("I don't have
// access...", "no record of that day", etc.) are now baked into the archives
// themselves. Feeding those back to the model as "context" causes it to
// parrot the same denial instead of answering — strip them out so recall
// context only contains real conversation, not the bug's own leftovers.
// The optional " (Telegram)" tag between "Assistant" and ":" (see channelTag
// in /api/chat) must still match here, or every stale reply sent over
// Telegram would leak into recall context untouched.
const STALE_NO_MEMORY_REPLY_PATTERN = /^Assistant(?: \(Telegram\))?:.*\b(don't have access to (our|any|the)|no record of|not in my (immediate )?memory|memory (starts fresh|is limited to|only (goes|holds))|no archived (conversation|mentions))\b/i;

function stripStaleNoMemoryReplies(messages: string[]): string[] {
  return messages.filter(line => !STALE_NO_MEMORY_REPLY_PATTERN.test(line));
}

// Spelled-out ordinals ("the first of August") alongside numeric ones
// ("1st of August" / "August 1st"). Longest names first so "twenty first"
// matches before the plain "first" inside it.
const ORDINAL_WORDS: Record<string, number> = {
  first: 1, second: 2, third: 3, fourth: 4, fifth: 5, sixth: 6, seventh: 7,
  eighth: 8, ninth: 9, tenth: 10, eleventh: 11, twelfth: 12, thirteenth: 13,
  fourteenth: 14, fifteenth: 15, sixteenth: 16, seventeenth: 17, eighteenth: 18,
  nineteenth: 19, twentieth: 20, "twenty first": 21, "twenty second": 22,
  "twenty third": 23, "twenty fourth": 24, "twenty fifth": 25, "twenty sixth": 26,
  "twenty seventh": 27, "twenty eighth": 28, "twenty ninth": 29, thirtieth: 30,
  "thirty first": 31
};

const ORDINAL_WORD_PATTERN = Object.keys(ORDINAL_WORDS)
  .sort((a, b) => b.length - a.length)
  .map(w => w.replace(" ", "[\\s-]"))
  .join("|");

const DAY_TOKEN_PATTERN = `\\d{1,2}(?:st|nd|rd|th)?|${ORDINAL_WORD_PATTERN}`;

function parseDayToken(token: string): number | null {
  const numeric = token.match(/^(\d{1,2})(?:st|nd|rd|th)?$/i);
  if (numeric) return parseInt(numeric[1], 10);
  const normalized = token.toLowerCase().replace(/[\s-]+/g, " ").trim();
  return ORDINAL_WORDS[normalized] ?? null;
}

// Looks for a DD/MM(/YYYY) numeric date, a "Month Day(, Year)" style date, or a "Day (of) Month(, Year)" style date (digits or spelled-out ordinals) in a message. 
// Numeric dates are parsed as DD/MM to match UK date order; year defaults to the current year when omitted.
function extractDateFromMessage(message: string): Date | null {
  const numeric = message.match(/\b(\d{1,2})[\/\-](\d{1,2})(?:[\/\-](\d{2,4}))?\b/);
  if (numeric) {
    const [, dayStr, monthStr, yearStr] = numeric;
    const day = parseInt(dayStr, 10);
    const month = parseInt(monthStr, 10) - 1;
    let year = yearStr ? parseInt(yearStr, 10) : new Date().getFullYear();
    if (yearStr && yearStr.length === 2) year += 2000;
    const d = new Date(year, month, day);
    if (!isNaN(d.getTime()) && month >= 0 && month <= 11) return d;
  }

  const monthDayPattern = new RegExp(
    `\\b(${MONTH_NAMES.join("|")})\\s+(${DAY_TOKEN_PATTERN})(?:,?\\s+(\\d{4}))?\\b`,
    "i"
  );
  const monthDayMatch = message.match(monthDayPattern);
  if (monthDayMatch) {
    const monthIndex = MONTH_NAMES.indexOf(monthDayMatch[1].toLowerCase());
    const day = parseDayToken(monthDayMatch[2]);
    const year = monthDayMatch[3] ? parseInt(monthDayMatch[3], 10) : new Date().getFullYear();
    if (day !== null) {
      const d = new Date(year, monthIndex, day);
      if (!isNaN(d.getTime())) return d;
    }
  }

  const dayMonthPattern = new RegExp(
    `\\b(?:the\\s+)?(${DAY_TOKEN_PATTERN})\\s+(?:of\\s+)?(${MONTH_NAMES.join("|")})(?:,?\\s+(\\d{4}))?\\b`,
    "i"
  );
  const dayMonthMatch = message.match(dayMonthPattern);
  if (dayMonthMatch) {
    const day = parseDayToken(dayMonthMatch[1]);
    const monthIndex = MONTH_NAMES.indexOf(dayMonthMatch[2].toLowerCase());
    const year = dayMonthMatch[3] ? parseInt(dayMonthMatch[3], 10) : new Date().getFullYear();
    if (day !== null) {
      const d = new Date(year, monthIndex, day);
      if (!isNaN(d.getTime())) return d;
    }
  }

  return null;
}

const RECALL_TRIGGER_PATTERN = /(what did (we|i) (talk|speak) about|what did (i|we) (say|discuss|mention)|do you remember (when|talking about|us talking about)|(do|does|did) (you|we) remember (what|when|where|who|how)|did we (talk|speak) about|have we (talked|spoken) about|what were we discussing)/i;

// "Do/did you remember ...?" is someone asking us to recall something, not an
// instruction to store a new memory — unlike an imperative "remember that X".
const REMEMBER_QUESTION_PATTERN = /\b(do|does|did)\s+(you|we)\s+remember\b/i;

// "I can't remember X" is the user describing their OWN forgetfulness — not
// an instruction for Noah to store anything — but it contains "remember"
// just as literally as an imperative would, so it needs the same carve-out.
const FORGETFUL_STATEMENT_PATTERN = /\b(i|we)\s+(can'?t|cannot|couldn'?t|could not|don'?t|do not)\s+remember\b/i;

// "yesterday", "this morning", "3 days ago", "on Monday" — only used once a
// message is already known to be about past conversations (otherwise
// "what's the weather today?" would read as a question about today's chat).
function extractRelativeDate(message: string): Date | null {
  const m = message.toLowerCase();
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const daysAgo = (n: number) => { const d = new Date(today); d.setDate(d.getDate() - n); return d; };
  if (/\bday before yesterday\b/.test(m)) return daysAgo(2);
  if (/\b(yesterday|last night)\b/.test(m)) return daysAgo(1);
  const WORDS: Record<string, number> = { a: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, couple: 2 };
  const ago = m.match(/\b(\d{1,2}|a|one|two|three|four|five|six|a couple of|couple of)\s+days?\s+ago\b/);
  if (ago) {
    const word = ago[1].replace(/^a couple of$|^couple of$/, "couple");
    const n = /^\d+$/.test(word) ? parseInt(word, 10) : WORDS[word];
    if (n) return daysAgo(n);
  }
  if (/\b(today|this (morning|afternoon|evening)|tonight|earlier today)\b/.test(m)) return today;
  const DAYS = ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"];
  const wd = m.match(/\b(?:on|last|this past|past)\s+(sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b/);
  if (wd) {
    const back = (today.getDay() - DAYS.indexOf(wd[1]) + 7) % 7 || 7;
    return daysAgo(back);
  }
  return null;
}

function extractTopicKeyword(message: string): string {
  const aboutMatch = message.match(/about\s+(.+?)[\?\.!]?$/i);
  if (aboutMatch) return aboutMatch[1].trim();
  return message.replace(RECALL_TRIGGER_PATTERN, "").trim();
}

function loadFile(filepath: string): string {
  try { return fs.readFileSync(filepath, 'utf8'); } catch { return ""; }
}

function writeFile(filepath: string, content: string): void {
  // Same reasoning as saveHistory() — memories/memory.json's parent
  // directory isn't guaranteed to exist on a fresh clone.
  fs.mkdirSync(path.dirname(filepath), { recursive: true });
  if (path.resolve(filepath) === path.resolve(MEMORY_FILE)) {
    // every change to memory.json, including an approved self-edit, keeps the copy before it
    backupJson(MEMORY_FILE, MEMORY_BACKUPS);
    writeFileSafely(filepath, content);
    return;
  }
  fs.writeFileSync(filepath, content, 'utf8');
}

// Swaps `match` for `replace` once, or returns null if the text isn't in the
// file. The model writes line breaks as "\n", but files saved on Windows (like
// personality.txt) use "\r\n", so an exact search finds nothing and the edit
// used to vanish without a word. Tries the text as written, then re-broken
// with the file's own line endings. (Slicing, not String.replace, so a "$&"
// in the new text isn't treated as a pattern.)
function replaceExactText(content: string, match: string, replace: string): string | null {
  if (!match) return null;
  const eol = content.includes("\r\n") ? "\r\n" : "\n";
  const fit = (s: string) => s.replace(/\r\n/g, "\n").replace(/\n/g, eol);
  for (const [m, r] of [[match, replace], [fit(match), fit(replace)]]) {
    const at = content.indexOf(m);
    if (at !== -1) return content.slice(0, at) + r + content.slice(at + m.length);
  }
  return null;
}

function loadMemory(): string {
  try {
    const { data } = loadJsonSafely(MEMORY_FILE, MEMORY_BACKUPS);
    return data === undefined ? "{}" : JSON.stringify(data, null, 2);
  } catch (err: any) {
    console.error("Failed to load memory:", err.message);
    return "{}";
  }
}

// Where "what's the weather tomorrow?" (no place named) is about: a place
// Noah has learned from conversation (a remembered fact whose key mentions
// a location/town/city/home), else NOAH_WEATHER_LOCATION from .env.
function weatherHomeLocation(): string | null {
  try {
    const facts = JSON.parse(loadMemory())?.facts ?? {};
    for (const [key, value] of Object.entries(facts)) {
      if (/(location|town|city|home|lives|address)/i.test(key) && typeof value === "string" && value.trim()) return value.trim();
    }
  } catch {
    // fall through to .env
  }
  return process.env.NOAH_WEATHER_LOCATION?.trim() || null;
}

// --- Picking up personal details in conversation (ask first) ---
// PERSONAL_DETAIL_HINT_PATTERN (backgroundPrompts.ts) is a cheap first pass
// so the extra model call only runs on messages that talk about the user's
// own life ("my sister...", "I work at...", "I'm allergic").
const MEMORY_FACT_KEY_PATTERN = /^[a-z][a-z0-9_]{0,59}$/;

function readMemoryFacts(): Record<string, unknown> {
  try {
    const facts = JSON.parse(fs.readFileSync(MEMORY_FILE, "utf8")).facts;
    return facts && typeof facts === "object" ? facts : {};
  } catch {
    return {};
  }
}

// Returns a fact worth asking about, or null. Never throws — a failed or
// odd extraction just means Noah doesn't ask this time.
// explicit = the user asked outright ("remember that ..."), so whatever they
// asked to remember is extracted even if it's not the kind of thing Noah
// would have offered to remember on its own.
async function suggestMemoryFact(message: string, explicit = false): Promise<PendingMemorySuggestion | null> {
  if (!explicit && !PERSONAL_DETAIL_HINT_PATTERN.test(message)) return null;

  const facts = readMemoryFacts();
  const prompt = memoryFactPrompt({ message, explicit, facts, today: new Date() });

  try {
    // Temperature 0: the same message should get the same decision.
    const raw = await callOllamaModel(prompt, 150, CHAT_MODEL, 30000, 0);
    const jsonText = raw.match(/\{[\s\S]*\}/)?.[0];
    if (!jsonText) {
      console.warn("[memory] Detail extraction returned no JSON:", raw.slice(0, 200));
      return null;
    }
    const parsed = JSON.parse(jsonText);
    if (parsed.remember !== true) {
      console.log("[memory] No lasting personal detail in this message.");
      return null;
    }

    const key = String(parsed.key ?? "").trim().toLowerCase().replace(/[\s-]+/g, "_");
    const rawValue = typeof parsed.value === "number" ? parsed.value : String(parsed.value ?? "").trim();
    const phrase = String(parsed.phrase ?? "").trim().replace(/[.!?]+$/, "");
    if (!MEMORY_FACT_KEY_PATTERN.test(key) || rawValue === "" || !phrase) return null;
    if (String(rawValue).length > 300 || phrase.length > 200) return null;

    // Already known with the same value, or turned down before — don't ask.
    if (key in facts && String(facts[key]).toLowerCase() === String(rawValue).toLowerCase()) return null;
    if (!explicit && declinedMemorySuggestions.has(`${key}=${String(rawValue).toLowerCase()}`)) return null;

    return { key, value: rawValue, phrase, createdAt: Date.now() };
  } catch (err: any) {
    console.warn("[memory] Detail extraction failed (skipping):", err.message);
    return null;
  }
}

// Saves an accepted suggestion straight into memory.json — the user's "yes"
// is the approval, so no draft/diff step. Refuses while a drafted
// self-modification of memory.json is waiting for approval, so the two
// can't overwrite each other.
function saveMemoryFact(key: string, value: string | number): boolean {
  if (pendingFiles.includes(MEMORY_FILE)) return false;
  let json: any;
  try {
    // A missing file starts fresh; one that can't be opened is left alone.
    json = loadJsonSafely(MEMORY_FILE, MEMORY_BACKUPS).data ?? {};
  } catch (err: any) {
    console.error("[memory] Not saved, memory.json couldn't be opened:", err.message);
    return false;
  }
  json.facts = json.facts && typeof json.facts === "object" ? json.facts : {};
  json.facts[key] = value;
  writeFile(MEMORY_FILE, JSON.stringify(json, null, 2));
  return true;
}

function runGitCommand(args: string[]): string {
  try {
    return execFileSync('git', args, { stdio: 'pipe' }).toString().trim();
  } catch (error: any) {
    return error.stderr?.toString().trim() || error.message;
  }
}

// Git initialization on startup
const setupGit = () => {
  const currentBranch = runGitCommand(["branch", "--show-current"]);
  if (!currentBranch) {
    runGitCommand(["add", "."]);
    runGitCommand(["commit", "-m", "Initial web commit"]);
    runGitCommand(["branch", "-M", "master"]);
  }
};
setupGit();

// Warm the models so by the time the real request comes in, the model is already loaded and ready to respond quickly.
// num_ctx must match the real calls (16384): a model loaded with a different
// context size gets reloaded on the first real request, wasting the warm-up.
fetch(OLLAMA_URL, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ model: CHAT_MODEL, prompt: "hi", stream: false, think: false, ...keepAliveFor(CHAT_MODEL), options: { num_predict: 1, num_ctx: 16384 } })
}).catch(() => {});

// --- Speech service (Whisper + Kokoro) auto-start ---
const SPEECH_SERVICE_DIR = process.env.SPEECH_SERVICE_DIR || path.join(process.cwd(), "speech");
const SPEECH_SERVICE_PORT = process.env.SPEECH_SERVICE_PORT ?? "5001";
const SPEECH_SERVICE_AUTOSTART = (process.env.SPEECH_SERVICE_AUTOSTART ?? "true").toLowerCase() !== "false";

// A service started with piped output: its lines go to this process's output, so they
// still reach the console or the launcher's log like before.
function pipeServiceOutput(child: ChildProcess): void {
  child.stdout?.on("data", (d) => process.stdout.write(d));
  child.stderr?.on("data", (d) => process.stderr.write(d));
}

let speechServiceProcess: ChildProcess | null = null;

function getVenvPythonPath(baseDir: string): string {
  const isWindows = process.platform === "win32";
  return path.join(
    baseDir,
    "venv",
    isWindows ? "Scripts" : "bin",
    isWindows ? "python.exe" : "python"
  );
}

async function isSpeechServiceRunning(): Promise<boolean> {
  try {
    const res = await fetch(`${SPEECH_SERVICE_URL}/health`, { signal: AbortSignal.timeout(1500) });
    return res.ok;
  } catch {
    return false;
  }
}

async function startSpeechService(): Promise<void> {
  if (!SPEECH_SERVICE_AUTOSTART) {
    console.log("[speech] Auto-start disabled (SPEECH_SERVICE_AUTOSTART=false).");
    return;
  }

  if (await isSpeechServiceRunning()) {
    console.log("[speech] Speech service already running on its own — skipping auto-start.");
    return;
  }

  const pythonPath = getVenvPythonPath(SPEECH_SERVICE_DIR);

  if (!fs.existsSync(pythonPath)) {
    console.warn(
      `[speech] No venv Python found at ${pythonPath} — voice features will be unavailable ` +
      `until the speech service venv is set up (see speech/requirements.txt) or started manually.`
    );
    return;
  }

  console.log(`[speech] Starting speech service (${pythonPath})...`);

  // The service must not share this process's console: a child on the same console
  // sits in the same Ctrl+C signal group, and uvicorn/asyncio's own startup on
  // Windows is a known trigger for a spurious console Ctrl+C event, which was
  // killing the whole `tsx watch server.ts` process right after this log line.
  // `detached: true` fixed that, but a detached process has no console at all, so
  // the venv's python.exe (which starts the real Python) made Windows open a
  // visible terminal for it, left open for as long as Noah ran. windowsHide: true
  // instead gives it a console of its own that has no window. Output is piped in
  // rather than inherited, so it doesn't share this console either.
  speechServiceProcess = spawn(
    pythonPath,
    ["-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", SPEECH_SERVICE_PORT],
    { cwd: SPEECH_SERVICE_DIR, stdio: ["ignore", "pipe", "pipe"], windowsHide: true, detached: process.platform !== "win32" }
  );
  pipeServiceOutput(speechServiceProcess);

  speechServiceProcess.on("error", (err) => {
    console.warn(`[speech] Failed to start speech service: ${err.message}`);
    speechServiceProcess = null;
  });

  speechServiceProcess.on("exit", (code, signal) => {
    console.log(`[speech] Speech service process exited (code=${code}, signal=${signal})`);
    speechServiceProcess = null;
  });
}

function stopSpeechService(): void {
  if (speechServiceProcess && !speechServiceProcess.killed) {
    console.log("[speech] Stopping speech service...");
    killProcessTree(speechServiceProcess);
  }
}

// --- Vision service (camera + facial recognition) auto-start ---
// CPU-only end to end (insightface/onnxruntime), so unlike speech there's no
// VRAM contention to worry about — this never needs withGpuExclusive().
// Defaults to NOT auto-starting, inverted from speech's default-on: a
// continuously-active webcam is a materially more visible trust surface than
// an on-demand mic, and this repo is public — nobody who clones it should
// get a webcam silently activated by an unrelated git pull + restart. See
// VISION_SETUP.md.
const VISION_SERVICE_DIR = process.env.VISION_SERVICE_DIR || path.join(process.cwd(), "vision");
const VISION_SERVICE_PORT = process.env.VISION_SERVICE_PORT ?? "5002";
const VISION_SERVICE_AUTOSTART = (process.env.VISION_SERVICE_AUTOSTART ?? "false").toLowerCase() === "true";

// --- Noah-wide settings (Settings panel) ---
// Things about Noah itself rather than one browser window — voice, speed,
// camera — so every window and the Telegram bridge share them. Any key left
// unset falls back to the .env default, so an empty/missing file behaves
// exactly like before this existed. Per-window things (which mic/speaker,
// barge-in) live in the browser's localStorage instead.
const SETTINGS_FILE = "settings.json";

interface NoahSettings {
  voice?: string;          // Kokoro voice id, e.g. "bm_george"
  speed?: number;          // Kokoro speed multiplier
  visionEnabled?: boolean; // overrides VISION_SERVICE_AUTOSTART
  emailEnabled?: boolean;  // read-only email (mail.ts); off unless switched on in Settings
  cameraIndex?: number;    // overrides VISION_CAMERA_INDEX
}

function loadNoahSettings(): NoahSettings {
  try {
    return JSON.parse(fs.readFileSync(SETTINGS_FILE, "utf8"));
  } catch {
    return {};
  }
}

let noahSettings: NoahSettings = loadNoahSettings();

function saveNoahSettings(): void {
  fs.writeFileSync(SETTINGS_FILE, JSON.stringify(noahSettings, null, 2));
}

function isVisionEnabled(): boolean {
  return noahSettings.visionEnabled ?? VISION_SERVICE_AUTOSTART;
}

function currentCameraIndex(): number {
  return noahSettings.cameraIndex ?? parseInt(process.env.VISION_CAMERA_INDEX ?? "0", 10);
}

// Python venv launchers on Windows run the real interpreter as a *child*
// process, so ChildProcess.kill() only ends the launcher and leaves the
// actual service running (still holding the camera and its port). Kill the
// whole tree instead.
function killProcessTree(child: ChildProcess): void {
  if (!child.pid) return;
  if (process.platform === "win32") {
    try {
      execFileSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" });
    } catch {
      // Already gone.
    }
  } else {
    child.kill();
  }
}

let visionServiceProcess: ChildProcess | null = null;

async function isVisionServiceRunning(): Promise<boolean> {
  try {
    const res = await fetch(`${VISION_SERVICE_URL}/health`, { signal: AbortSignal.timeout(1500) });
    return res.ok;
  } catch {
    return false;
  }
}

async function startVisionService(): Promise<void> {
  if (!isVisionEnabled()) {
    console.log("[vision] Camera is off (turn it on in Settings, or set VISION_SERVICE_AUTOSTART=true).");
    return;
  }

  if (await isVisionServiceRunning()) {
    console.log("[vision] Vision service already running on its own — skipping auto-start.");
    return;
  }

  const pythonPath = getVenvPythonPath(VISION_SERVICE_DIR);

  if (!fs.existsSync(pythonPath)) {
    console.warn(
      `[vision] No venv Python found at ${pythonPath} — facial recognition will be unavailable ` +
      `until the vision service venv is set up (see vision/requirements.txt) or started manually.`
    );
    return;
  }

  console.log(`[vision] Starting vision service (${pythonPath})...`);

  // Own hidden console, output piped (see startSpeechService above for why).
  visionServiceProcess = spawn(
    pythonPath,
    ["-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", VISION_SERVICE_PORT],
    {
      cwd: VISION_SERVICE_DIR,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
      detached: process.platform !== "win32",
      // Camera chosen in Settings (falls back to VISION_CAMERA_INDEX / 0).
      env: { ...process.env, VISION_CAMERA_INDEX: String(currentCameraIndex()) }
    }
  );

  pipeServiceOutput(visionServiceProcess);

  visionServiceProcess.on("error", (err) => {
    console.warn(`[vision] Failed to start vision service: ${err.message}`);
    visionServiceProcess = null;
  });

  visionServiceProcess.on("exit", (code, signal) => {
    console.log(`[vision] Vision service process exited (code=${code}, signal=${signal})`);
    visionServiceProcess = null;
  });
}

function stopVisionService(): void {
  if (visionServiceProcess && !visionServiceProcess.killed) {
    console.log("[vision] Stopping vision service...");
    killProcessTree(visionServiceProcess);
  }
}

// Finds whatever is listening on a local port (Windows only). Used so the
// Settings camera switch can stop a vision service this process didn't
// spawn — e.g. one left running across a `tsx watch` reload, which loses the
// ChildProcess handle but not the service.
function pidListeningOn(port: string): number | null {
  if (process.platform !== "win32") return null;
  try {
    const out = execFileSync("netstat", ["-ano", "-p", "TCP"], { encoding: "utf8", windowsHide: true });
    for (const line of out.split(/\r?\n/)) {
      const cols = line.trim().split(/\s+/);
      if (cols.length >= 5 && cols[3] === "LISTENING" && cols[1].endsWith(`:${port}`)) {
        const pid = parseInt(cols[4], 10);
        if (pid > 0) return pid;
      }
    }
  } catch {
    // netstat unavailable — fall through.
  }
  return null;
}

// Settings "turn off": stops the vision service however it was started.
async function stopVisionServiceFully(): Promise<void> {
  stopVisionService();
  if (await waitForCondition(async () => !(await isVisionServiceRunning()), 4000)) return;
  const pid = pidListeningOn(VISION_SERVICE_PORT);
  if (pid) {
    console.log(`[vision] Stopping vision service not started by this process (pid ${pid})...`);
    try {
      execFileSync("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore" });
    } catch {
      // Already gone.
    }
  }
  await waitForCondition(async () => !(await isVisionServiceRunning()), 6000);
}

async function waitForCondition(check: () => Promise<boolean>, timeoutMs: number): Promise<boolean> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await check()) return true;
    await new Promise(r => setTimeout(r, 300));
  }
  return false;
}

// Used when the camera choice changes: stop, wait until the old process has
// actually let go of the camera/port, then start on the new camera.
async function restartVisionService(): Promise<void> {
  await stopVisionServiceFully();
  await startVisionService();
}

// Camera names for the Settings dropdown. OpenCV (the vision service) opens
// cameras by DirectShow index; Windows' device list is assumed to be in the
// same order, which holds for the usual single-webcam setup. Cached briefly
// since it shells out to PowerShell.
let cameraListCache: { at: number; names: string[] } | null = null;

function listCameras(): Promise<string[]> {
  if (process.platform !== "win32") return Promise.resolve([]);
  if (cameraListCache && Date.now() - cameraListCache.at < 30000) return Promise.resolve(cameraListCache.names);
  return new Promise(resolve => {
    execFile(
      "powershell",
      ["-NoProfile", "-Command", "Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue | Where-Object Status -eq 'OK' | ForEach-Object FriendlyName"],
      { timeout: 8000, windowsHide: true },
      (err, stdout) => {
        const names = err ? [] : String(stdout).split(/\r?\n/).map(s => s.trim()).filter(Boolean);
        cameraListCache = { at: Date.now(), names };
        resolve(names);
      }
    );
  });
}

// Best-effort — if a model isn't currently loaded this just errors quietly,
// which is fine, that's already the state we want.
function unloadOllamaModels(): void {
  for (const model of [CHAT_MODEL, CODE_MODEL]) {
    try {
      execFileSync("ollama", ["stop", model], { stdio: "pipe", timeout: 10000 });
    } catch {
      // Not loaded, or ollama isn't on PATH — either way, nothing to clean up.
    }
  }
}

// Some local generation steps (Hunyuan3D's shape stage ~6GB, Zero123++'s
// novel-view synthesis ~5GB, SDXL pose-guided seed generation ~8GB with
// enable_model_cpu_offload, Hunyuan3D-2's texture+paint stage ~7.2GB also
// with enable_model_cpu_offload — all confirmed live, not estimated) need
// more VRAM than is comfortably free once Ollama (two resident models) and
// the speech service are also holding their share. This frees the other
// two first, runs the heavy step, then always restores them afterward
// (even on failure) via finally. Voice input/output is unavailable for the
// duration; the next Ollama reply after this also pays a one-time
// model-reload cost.
//
// Deliberately kept even on a 16GB card: this doesn't guard against the
// generation steps contending with each other (they're separate spawned
// processes — one's VRAM is released before the next starts), it guards
// against Ollama/speech contending with any one of them, which is still a
// real risk now that up to four back-to-back GPU-heavy steps can run in
// one request. Revisit once there's real headroom data, not before.
// Speech only needs stopping if .env puts it on the GPU. By default Whisper
// and Kokoro both run on the CPU (see speech/server.py), so stopping it
// freed no VRAM and only left Noah deaf for the whole job — "how long will
// it take?" couldn't even be asked out loud.
function speechUsesGpu(): boolean {
  return (process.env.WHISPER_DEVICE ?? "cpu").toLowerCase() !== "cpu"
    || (process.env.KOKORO_USE_GPU ?? "").toLowerCase() === "true";
}

async function withGpuExclusive<T>(fn: () => Promise<T>): Promise<T> {
  const pauseSpeech = speechUsesGpu();
  unloadOllamaModels();
  if (pauseSpeech) stopSpeechService();
  gpuExclusiveTaskRunning = true;
  // kill() is fire-and-forget (SIGTERM) — give the process a moment to
  // actually exit and release VRAM before starting the heavy step.
  await new Promise(r => setTimeout(r, 2000));
  try {
    return await fn();
  } finally {
    if (pauseSpeech) startSpeechService();
    gpuExclusiveTaskRunning = false;
  }
}

startSpeechService();
startVisionService();
startTelegramBot();
startMcpServers();

// --- Bambu Connect (official print handoff) ---
// See PRINTER_SETUP.md. Bambu Lab's own desktop relay app — chosen over a
// direct MQTT/FTP connection specifically because that path requires
// LAN-only + Developer Mode on the printer, which drops Bambu Handy and
// remote cloud access entirely. Bambu Connect keeps the printer on normal
// Cloud mode. Trade-off: this is a one-directional handoff (Noah opens the
// file in Bambu Connect, the user confirms in ITS window) — there's no
// channel back to Noah for live print status, so unlike a direct MQTT link
// this can't report PRINTING/PAUSED/percent-complete.
function isBambuConnectInstalled(): boolean {
  try {
    execFileSync("reg", ["query", "HKCR\\bambu-connect"], { stdio: "pipe", timeout: 3000 });
    return true;
  } catch {
    return false;
  }
}

// URL scheme is beta and undocumented beyond Bambu's own wiki page — Bambu
// Lab could change it without notice. Confirmed live: launching via
// `cmd /c start` mangles the URL — cmd.exe reinterprets '&' as a command
// separator and '%XX' percent-encoding as environment-variable expansion,
// so Bambu Connect ended up receiving an empty path. rundll32's
// FileProtocolHandler hands the URL straight to Windows' registered
// protocol handler without going through cmd.exe's parsing at all, which
// fixed it (verified: Bambu Connect showed the correct filename after
// switching to this).
function launchBambuConnect(gcodePath: string, name: string): { success: boolean; error?: string } {
  const url = `bambu-connect://import-file?path=${encodeURIComponent(gcodePath)}&name=${encodeURIComponent(name)}&version=1.0.0`;
  try {
    spawn("rundll32", ["url.dll,FileProtocolHandler", url], { detached: true, stdio: "ignore" }).unref();
    return { success: true };
  } catch (err) {
    return { success: false, error: (err as Error).message };
  }
}

app.get('/api/status', (_, res) => {
  res.json({
    activeDraftBranch,
    pendingFiles,
    historySize: conversationHistory.length
  });
});

interface GpuStats {
  utilizationPercent: number;
  temperatureC: number;
  vramUsedMB: number;
  vramTotalMB: number;
}

// In the background: the page asks every few seconds, and waiting for nvidia-smi would hold everything else up
// (including a reply as it streams).
function getGpuStats(): Promise<GpuStats | null> {
  return new Promise(resolve => {
    execFile("nvidia-smi", [
      "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
      "--format=csv,noheader,nounits"
    ], { encoding: "utf8", timeout: 3000, windowsHide: true }, (err, output) => {
      // An error means no NVIDIA GPU, no driver, or nvidia-smi not on PATH.
      const [util, temp, used, total] = err ? [] : String(output).trim().split(",").map(s => parseFloat(s.trim()));
      if ([util, temp, used, total].some(v => v === undefined || Number.isNaN(v))) return resolve(null);
      resolve({ utilizationPercent: util, temperatureC: temp, vramUsedMB: used, vramTotalMB: total });
    });
  });
}

// Real, live data (actual file sizes of models already pulled) — same
// base-URL-rewrite trick already used for /api/version and /api/embeddings
// above, applied to Ollama's own /api/tags endpoint. Not used anywhere in
// this project before now.
const OLLAMA_TAGS_URL = OLLAMA_URL.replace(/\/api\/generate$/, "/api/tags");

interface PulledModel {
  name: string;
  sizeBytes: number;
}

async function listPulledModels(): Promise<PulledModel[]> {
  try {
    const res = await fetch(OLLAMA_TAGS_URL, { signal: AbortSignal.timeout(3000) });
    if (!res.ok) return [];
    const data = await res.json() as { models?: { name: string; size: number }[] };
    return (data.models ?? []).map(m => ({ name: m.name, sizeBytes: m.size }));
  } catch {
    return [];
  }
}

// Approximate VRAM figures for common Q4_K_M-quantization builds of models
// a home user would realistically consider pulling — manually curated, NOT
// live-confirmed the way the image-pipeline VRAM figures elsewhere in this
// file are (those come from real measured peaks; these are reasonable
// estimates for models that may not even be pulled yet). Needs occasional
// manual upkeep as new model families become popular — an accepted,
// deliberate limitation, not an oversight. The reply text built from this
// table says so explicitly, not just this comment.
const OLLAMA_MODEL_VRAM_TABLE: { name: string; approxVramGB: number }[] = [
  { name: "llama3.2:1b", approxVramGB: 1.5 },
  { name: "llama3.2:3b", approxVramGB: 2.5 },
  { name: "llama3.1:8b", approxVramGB: 5.5 },
  { name: "llama3.1:70b", approxVramGB: 43 },
  { name: "qwen2.5:7b", approxVramGB: 5 },
  { name: "qwen2.5:14b", approxVramGB: 9.5 },
  { name: "qwen2.5:32b", approxVramGB: 20 },
  { name: "mistral:7b", approxVramGB: 5 },
  { name: "mixtral:8x7b", approxVramGB: 27 },
  { name: "phi3:mini", approxVramGB: 2.5 },
  { name: "phi3:medium", approxVramGB: 8.5 },
  { name: "gemma2:9b", approxVramGB: 6.5 },
  { name: "gemma2:27b", approxVramGB: 17 },
  { name: "codellama:13b", approxVramGB: 8.5 },
  { name: "deepseek-r1:7b", approxVramGB: 5 },
  { name: "deepseek-r1:14b", approxVramGB: 9.5 }
];

interface ModelRecommendationData {
  totalVramGB: number | null;
  pulled: { name: string; sizeGB: number; fits: boolean | null }[];
  suggestions: { name: string; approxVramGB: number }[];
}

// Pure data-gathering, shared by the chat-based model-recommend intent
// (which wraps this in recallContext prose) and GET /api/models/overview
// (which returns it as-is plus an LLM-generated pros/cons layer) — kept as
// one function so the two surfaces can't drift on the fits/exceeds-VRAM
// logic the way a duplicated copy eventually would.
function buildModelRecommendationData(pulled: PulledModel[], gpu: GpuStats | null): ModelRecommendationData {
  const pulledNames = new Set(pulled.map(m => m.name));
  const totalVramGB = gpu ? gpu.vramTotalMB / 1024 : null;

  const pulledData = pulled.map(m => {
    const sizeGB = m.sizeBytes / 1e9;
    const fits = totalVramGB !== null ? sizeGB <= totalVramGB : null;
    return { name: m.name, sizeGB, fits };
  });

  // Only suggest table entries not already pulled, and only ones that
  // would plausibly fit — "plausibly" because these are approximate
  // figures, not measured peaks, so the fit call itself is a judgment
  // call, not a guarantee.
  const suggestions = totalVramGB !== null
    ? OLLAMA_MODEL_VRAM_TABLE.filter(m => !pulledNames.has(m.name) && m.approxVramGB <= totalVramGB * 0.85)
    : [];

  return { totalVramGB, pulled: pulledData, suggestions };
}

// Shared by the chat-based "compare X and Y on: ..." intent and
// POST /api/models/compare — runs the same prompt against two models in
// parallel, each independently try/caught so one failure doesn't blank out
// the other's real result.
async function runModelComparison(modelA: string, modelB: string, prompt: string): Promise<{ model: string; response: string | null; error?: string }[]> {
  const runOne = async (modelName: string): Promise<{ model: string; response: string | null; error?: string }> => {
    try {
      // 400 (the original limit) cut real answers off mid-sentence for
      // anything beyond a short conversational reply — confirmed live with
      // a "write a function, with comments" prompt, where both models were
      // still mid-explanation when they hit it. Comparison is already a
      // deliberate, wait-for-it user action, so a generous budget (and a
      // matching longer timeout below) is worth it over truncated answers.
      const raw = await callOllamaModel(prompt, 1500, modelName, 120000);
      return { model: modelName, response: raw.trim() };
    } catch (err: any) {
      return { model: modelName, response: null, error: err.message };
    }
  };
  return Promise.all([runOne(modelA), runOne(modelB)]);
}

// --- Offers and claims to make a picture or 3D model ---
// Pictures and 3D models only come from their own pipelines, which return
// before the chat reply. So a chat reply that says one is being made ("I'm
// starting the mesh generation now") is false, and an offer ("Would you
// like me to make a 3D model of it?") goes nowhere unless it's remembered.
const MADE_3D_WORDS = String.raw`(?:3d (?:models?|prints?|mesh(?:es)?|versions?)|mesh(?:es)?|\.?stl|bust|figurine|statue|sculpture)`;
const MADE_IMAGE_WORDS = String.raw`(?:images?|pictures?|drawings?|illustrations?|paintings?|artwork|wallpapers?)`;
const MAKE_VERBS = String.raw`(?:start(?:ing)?|generat(?:e|ing)|creat(?:e|ing)|mak(?:e|ing)|build(?:ing)?|render(?:ing)?|draw(?:ing)?|kick(?:ing)? off|work(?:ing)? on)`;
const claimPattern = (things: string) => new RegExp(String.raw`\b(?:i'?m|i am|i'?ll|i will|let me|now)\s+(?:now\s+|going to\s+|just\s+|currently\s+|already\s+)?${MAKE_VERBS}\b[^.!?\n]{0,60}\b${things}\b`, "i");
const offerPattern = (things: string) => new RegExp(String.raw`\b(?:would you like me to|do you want me to|want me to|shall i|should i|i can|i could)\b[^.?!\n]{0,80}\b${things}\b[^?\n]{0,120}\?`, "i");
const GENERATION_CLAIM = { "3D": claimPattern(MADE_3D_WORDS), IMAGE: claimPattern(MADE_IMAGE_WORDS) };
const GENERATION_OFFER = { "3D": offerPattern(MADE_3D_WORDS), IMAGE: offerPattern(MADE_IMAGE_WORDS) };

// What a reply claims or offers to make, if anything. 3D wins a tie — "a 3D
// model from a picture" is about the model.
function generationInReply(reply: string): { kind: "3D" | "IMAGE"; claim: boolean } | null {
  for (const kind of ["3D", "IMAGE"] as const) {
    if (GENERATION_CLAIM[kind].test(reply)) return { kind, claim: true };
  }
  for (const kind of ["3D", "IMAGE"] as const) {
    if (GENERATION_OFFER[kind].test(reply)) return { kind, claim: false };
  }
  return null;
}

// The request a "yes" will run, worded so the pipeline recognises it
// ("make a 3D model of a Spider-Man bust"), or null if the 4B can't tell
// what it was meant to be of.
async function generationRequestFor(kind: "3D" | "IMAGE", reply: string): Promise<string | null> {
  try {
    const raw = await callOllamaModel(generationSubjectPrompt(kind, conversationHistory.slice(-6).join("\n"), reply), 20, CHAT_MODEL, 15000, 0);
    const subject = raw.split("\n")[0].replace(/^["'\s]+|["'.\s]+$/g, "").trim();
    if (!subject || /^none\b/i.test(subject) || subject.length > 80) return null;
    return kind === "3D" ? `make a 3D model of ${subject}` : `generate a picture of ${subject}`;
  } catch {
    return null;
  }
}

// --- Speed benchmark ("which is faster, gemma or qwen?") ---
// Unlike runModelComparison (which compares answers, in parallel), this
// measures real generation speed, so models run one at a time — running
// them together would make them compete for the GPU and skew the numbers.

const BENCHMARK_REQUEST_PATTERN = /\b(benchmark|speed[- ]?test|tokens?\s*(per|\/)\s*s(ec(ond)?)?|t\/s|(run|do)\s+(a\s+|an\s+)?(quick\s+)?(local\s+)?(inference|speed|latency|performance)\s+test|test\s+(the\s+)?(speed|latency)|(compare|test)\b.{0,30}\b(speed|latency|performance)|(which|what)\s+(model\s+|one\s+)?(is|runs|would be)\s+faster|how\s+fast\s+(is|does|are|do|can|would)|(faster|slower|quicker)\s+than)\b/i;
// Noah offering to run one ("Want me to run a quick test ...?"), so a
// plain "yes" can start it.
const BENCHMARK_OFFER_PATTERN = /\b(run|do|perform|try|want me to|shall i|should i|would you like me to|i can|i could)\b[^.?!\n]{0,80}\b(test|benchmark)\w*\b[^?\n]{0,120}\?/i;
const BENCHMARK_PROMPT = "Explain in about 150 words how a rainbow forms.";
const BENCHMARK_MAX_TOKENS = 200;
const BENCHMARK_MAX_MODELS = 3;

// Matches loose model mentions ("Gemma 4 12B", "qwen 9b", "qwen3.5:4b")
// against what's actually pulled. A family name is required; a size
// ("12b") or version ("gemma 4") narrows it down. Variants like "coder"
// only count if named. Within a family, every model whose size was named
// is kept ("qwen 4b vs 9b"); otherwise the single best guess, preferring
// Noah's own models, then the smallest.
function resolveModelMentions(text: string, pulled: PulledModel[]): string[] {
  const lower = text.toLowerCase();
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const byFamily = new Map<string, { name: string; score: number; size: number; at: number }[]>();

  for (const m of pulled) {
    const name = m.name.toLowerCase();
    if (/embed/.test(name)) continue;
    const [base, tag = ""] = name.split(":");
    const family = base.match(/^[a-z]+/)?.[0] ?? base;
    const version = base.slice(family.length).match(/^[\d.]+/)?.[0] ?? "";
    const variant = base.includes("-") ? base.split("-").slice(1).join(" ") : "";

    let score: number;
    let at: number;
    const exactAt = lower.indexOf(name);
    // "noah" is also the assistant's name, so "Hey Noah, ..." must not count
    // as a mention of noah:4b — only the full model name does.
    if (family === "noah" && exactAt < 0) continue;
    if (exactAt >= 0) {
      score = 100;
      at = exactAt;
    } else {
      const familyMatch = new RegExp(`\\b${esc(family)}`).exec(lower);
      if (!familyMatch) continue;
      if (variant && !lower.includes(variant)) continue;
      at = familyMatch.index;
      score = 1;
      if (tag && tag !== "latest" && new RegExp(`\\b${esc(tag)}\\b`).test(lower)) score += 3;
      if (version && new RegExp(`${esc(family)}[\\s-]*${esc(version)}(?![\\d.])`).test(lower)) score += 2;
    }
    const key = family + (variant ? `-${variant}` : "");
    if (!byFamily.has(key)) byFamily.set(key, []);
    byFamily.get(key)!.push({ name: m.name, score, size: m.sizeBytes, at });
  }

  const chosen: { name: string; at: number }[] = [];
  for (const list of byFamily.values()) {
    const named = list.filter(x => x.score >= 4);
    if (named.length > 0) {
      chosen.push(...named);
      continue;
    }
    const best = Math.max(...list.map(x => x.score));
    const ties = list.filter(x => x.score === best);
    const pick = ties.find(x => x.name === CHAT_MODEL) ?? ties.find(x => x.name === CODE_MODEL) ?? ties.sort((a, b) => a.size - b.size)[0];
    chosen.push(pick);
  }
  return chosen.sort((a, b) => a.at - b.at).map(x => x.name).slice(0, BENCHMARK_MAX_MODELS);
}

interface BenchmarkResult {
  model: string;
  tokens?: number;
  tokensPerSec?: number;
  loadSec?: number;
  totalSec?: number;
  error?: string;
}

const OLLAMA_PS_URL = OLLAMA_URL.replace(/\/api\/generate$/, "/api/ps");

// Other models sitting in VRAM push the tested one partly onto the CPU —
// seen live: gemma4:12b measured 25 tok/s with two qwen models loaded and
// 48 tok/s without. Unloading them first makes each result fair; Noah's
// own model just reloads on the next message.
async function unloadOtherModels(keep: string): Promise<void> {
  try {
    const ps = await (await fetch(OLLAMA_PS_URL, { signal: AbortSignal.timeout(3000) })).json() as { models?: { name: string }[] };
    for (const m of ps.models ?? []) {
      if (m.name === keep) continue;
      await fetch(OLLAMA_URL, {
        method: "POST",
        signal: AbortSignal.timeout(15000),
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: m.name, keep_alive: 0 })
      }).catch(() => {});
    }
  } catch {
    // Can't see what's loaded — run anyway.
  }
}

async function benchmarkModel(model: string): Promise<BenchmarkResult> {
  // Models Noah doesn't normally use are unloaded straight after, so the
  // benchmark doesn't leave VRAM tied up.
  const isNoahModel = model === CHAT_MODEL || model === CODE_MODEL;
  await unloadOtherModels(model);
  const started = Date.now();
  try {
    const res = await fetch(OLLAMA_URL, {
      method: "POST",
      signal: AbortSignal.timeout(150000),
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        prompt: BENCHMARK_PROMPT,
        stream: false,
        think: false,
        ...(isNoahModel ? {} : { keep_alive: 0 }),
        // Same context size Noah uses, so an already-loaded model isn't
        // reloaded just for the test.
        options: { num_predict: BENCHMARK_MAX_TOKENS, temperature: 0, num_ctx: 16384 }
      })
    });
    if (!res.ok) throw new Error(`Ollama returned ${res.status} ${await res.text().catch(() => "")}`.trim());
    const d = await res.json() as { eval_count?: number; eval_duration?: number; load_duration?: number };
    if (!d.eval_count || !d.eval_duration) throw new Error("Ollama didn't report timing");
    return {
      model,
      tokens: d.eval_count,
      tokensPerSec: d.eval_count / (d.eval_duration / 1e9),
      loadSec: (d.load_duration ?? 0) / 1e9,
      totalSec: (Date.now() - started) / 1000
    };
  } catch (err: any) {
    return { model, error: err.name === "TimeoutError" ? "timed out after 150s" : err.message };
  }
}

function getGpuName(): string | null {
  try {
    return execFileSync("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"], { encoding: "utf8", timeout: 3000 }).split(/\r?\n/)[0].trim() || null;
  } catch {
    return null;
  }
}

async function runSpeedBenchmark(models: string[]): Promise<string> {
  const pulled = await listPulledModels();
  const vramBytes = ((await getGpuStats())?.vramTotalMB ?? 0) * 1024 * 1024;
  const results: BenchmarkResult[] = [];
  for (const m of models) {
    console.log(`[benchmark] Running ${m}...`);
    results.push(await benchmarkModel(m));
  }
  console.log("[benchmark] Results:", JSON.stringify(results));

  const gpu = getGpuName();
  const lines = [`Measured on ${gpu ?? "this PC"} — same prompt for each, up to ${BENCHMARK_MAX_TOKENS} tokens, one model at a time:`];
  for (const r of results) {
    if (r.error) {
      lines.push(`- ${r.model}: failed (${r.error})`);
      continue;
    }
    const size = pulled.find(p => p.name === r.model)?.sizeBytes ?? 0;
    const notes = [
      r.loadSec! < 0.5 ? "already loaded" : `${r.loadSec!.toFixed(1)}s to load`,
      `${r.totalSec!.toFixed(1)}s total`
    ];
    if (vramBytes && size > vramBytes) notes.push("too big for the GPU's memory, so part of it runs on the CPU");
    lines.push(`- ${r.model}: ${r.tokensPerSec!.toFixed(1)} tokens/sec (${notes.join(", ")})`);
  }

  const ok = results.filter(r => !r.error).sort((a, b) => b.tokensPerSec! - a.tokensPerSec!);
  if (ok.length >= 2) {
    const [fast, slow] = [ok[0], ok[ok.length - 1]];
    lines.push(`${fast.model} was the fastest — ${(fast.tokensPerSec! / slow.tokensPerSec!).toFixed(1)}x ${slow.model}'s speed. Speed isn't everything, though: bigger models usually give better answers.`);
  }
  return lines.join("\n");
}

async function isServiceHealthy(url: string, timeoutMs = 2000): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    const res = await fetch(url, { signal: controller.signal });
    clearTimeout(timeout);
    return res.ok;
  } catch {
    return false;
  }
}

// Fusion 360 auto-updates itself, and each update gets a new hash-named
// folder under webdeploy/production — hardcoding a specific one would break
// the next time it updates. Globbing for whichever folder currently has the
// launcher keeps this working across updates with no maintenance.
function findFusionLauncher(): string | null {
  const base = path.join(process.env.LOCALAPPDATA ?? "", "Autodesk", "webdeploy", "production");
  try {
    for (const dir of fs.readdirSync(base)) {
      const launcherPath = path.join(base, dir, "FusionLauncher.exe");
      if (fs.existsSync(launcherPath)) return launcherPath;
    }
  } catch {
    // webdeploy folder missing entirely — Fusion likely isn't installed
    // under the default per-user location.
  }
  return null;
}

// Launches Fusion 360 if the bridge isn't reachable, then polls (rather than
// guessing a fixed delay) since it's a heavy desktop app that can take a
// while to start — real feedback beats a blind wait. Capped at 60s so the
// rest of the pipeline (search/generation) still fits inside the overall
// 180s request timeout on a first-launch request.
async function ensureFusionBridgeAvailable(): Promise<{ available: boolean; justLaunched: boolean }> {
  if (await isServiceHealthy(`${FUSION_BRIDGE_URL}/health`)) {
    return { available: true, justLaunched: false };
  }

  const launcherPath = findFusionLauncher();
  if (!launcherPath) {
    return { available: false, justLaunched: false };
  }

  spawn(launcherPath, [], { detached: true, stdio: "ignore" }).unref();

  const deadline = Date.now() + 60000;
  while (Date.now() < deadline) {
    await new Promise(r => setTimeout(r, 5000));
    if (await isServiceHealthy(`${FUSION_BRIDGE_URL}/health`)) {
      return { available: true, justLaunched: true };
    }
  }
  return { available: false, justLaunched: true };
}

interface FusionExecutionResult {
  success: boolean;
  error?: string | null;
}

// Talks to the NoahFusionBridge add-in (fusion-bridge/NoahFusionBridge) —
// a local HTTP server that only exists while Fusion 360 is running with that
// add-in active. Executes generated Python against the live Fusion API on
// Fusion's main thread (see the add-in's own comments for why that hand-off
// is necessary) and reports back whether it actually succeeded.
async function executeFusionScript(code: string): Promise<FusionExecutionResult> {
  try {
    const res = await fetch(`${FUSION_BRIDGE_URL}/execute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
      signal: AbortSignal.timeout(35000)
    });

    if (!res.ok) {
      return { success: false, error: `Fusion bridge returned HTTP ${res.status}` };
    }

    return await res.json() as FusionExecutionResult;
  } catch (err: any) {
    return {
      success: false,
      error: `Could not reach the Fusion 360 bridge at ${FUSION_BRIDGE_URL}: ${err.message}. ` +
        `Is Fusion 360 running with the NoahFusionBridge add-in active?`
    };
  }
}

// Lets a request override the auto-searched reference image with a specific
// one (e.g. "...in fusion 360: https://example.com/photo.jpg") — needed for
// subjects like "controller holder" where every real product photo shows the
// item in use, so no search phrasing can reliably find a clean shot.
const IMAGE_URL_PATTERN = /(https?:\/\/\S+?\.(?:jpe?g|png|webp|gif)(?:\?\S*)?)(?=[\s.,;!?]|$)/i;

function extractImageUrl(message: string): string | null {
  const match = message.match(IMAGE_URL_PATTERN);
  return match ? match[1] : null;
}

// Pulls the named subject out of an image-based Fusion request (e.g. "create
// a 3d model of spiderman in fusion" -> "spiderman") so it can be used as
// both the image search query and the reply text, without needing a
// dedicated Ollama call to extract a noun phrase.
// Matches a trailing sizing instruction (e.g. ", make it 5cm", "5cm tall",
// "about 2 inches") so it can be stripped before subject extraction — left
// in place, it either gets glued onto the subject text (breaking the image
// search query) or its own "make" verb gets caught by the verb-stripping
// regex below, leaving a mangled leftover like "it 5cm".
const SIZE_CLAUSE_PATTERN = /,?\s*\b(?:make (?:it|the model)\s+|about\s+|roughly\s+|sized?\s+(?:at\s+)?|at\s+)?\d+(?:\.\d+)?\s?(?:millimeters?|mm|centimeters?|cm|meters?|m|inches?|in|feet|ft)\b(?:\s+(?:tall|high|wide|long|in\s+(?:height|size)))?/i;

function extractFusionSubject(message: string): string {
  const withoutUrl = message.replace(IMAGE_URL_PATTERN, "").trim();
  const withoutSize = withoutUrl.replace(SIZE_CLAUSE_PATTERN, "").trim();
  const ofMatch = withoutSize.match(/\bof\s+(?:a|an|the)\s+(.+?)[\?\.!]*$/i) ?? withoutSize.match(/\bof\s+(.+?)[\?\.!]*$/i);
  // Without "of", drop the request's own wording too: "generate me a
  // Spider-Man bust" -> "Spider-Man bust", not "me Spider-Man bust".
  const raw = ofMatch ? ofMatch[1] : withoutSize
    .replace(/\b(create|make|generate|build|design|sculpt|print)\b/gi, "")
    .replace(/\b(can|could|would|will) you\b|\b(please|for me|me|us|noah)\b/gi, "")
    .replace(/\b(a|an|the)\b/gi, "")
    .replace(/\s{2,}/g, " ");
  // The "of ..." match is greedy to end-of-string, so it swallows trailing
  // trigger phrases too (e.g. "of a fox in fusion 360" -> "fox in fusion
  // 360") — strip those out regardless of which branch produced the string.
  const cleaned = raw
    .replace(/\b(3d models?|3d shapes?|cad models?|in fusion(?: ?360)?)\b/gi, "")
    .replace(/[,\s]+please\b/gi, "")
    .replace(/[:,.!?\s]+$/, "")
    .trim();
  // A supplied URL leaves only a filler word behind (e.g. "this", "that") —
  // swap in something readable for the reply text instead.
  return cleaned && !/^(this|that|it)$/i.test(cleaned) ? cleaned : "the provided reference image";
}

// Requires an explicit "3d model"/"cad model"/"in fusion" mention alongside
// a creation verb — kept deliberately narrow since this triggers real code
// execution inside a running Fusion 360 session, not just a chat response.
// Top-level (moved out of the handler) so isStickySearchFollowup can test
// against it directly — confirmed live that a sticky search/headlines
// follow-up window swallowed an unrelated, clearly-distinct request ("make
// me an image of X" right after a headlines exchange) before it ever
// reached its own trigger pattern, since isStickySearchFollowup is computed
// before looksLikeFusionRequest/looksLikeImageGenRequest exist as
// variables and couldn't previously exclude either of them.
const FUSION_TRIGGER_PATTERN = /\b(create|make|generate|build|design|remove|delete|clear)\b.{0,40}\b(3d models?|3d shapes?|cad models?|in fusion(?: ?360)?)\b/i;

// Plain "generate an image of X" is a different intent than a 3D-model
// request: FUSION_TRIGGER_PATTERN above requires an explicit "3d model"/
// "cad model"/"in fusion" phrase, this one requires an image/picture noun
// instead, so the two are disjoint by construction for any normal message.
// Top-level (not handler-local, unlike most other trigger patterns) since
// extractImageGenPrompt below and isStickySearchFollowup both need it.
const IMAGE_GEN_TRIGGER_PATTERN = /\b(create|make|generate|draw|paint|design)\b.{0,40}\b(image|picture|photo|illustration|artwork|drawing|painting|wallpaper)\b/i;

// "Generate me a Spider-Man bust" — a printable object is a 3D model even
// without the words "3D model" (seen live: it fell through to chat, which
// then claimed to be making one). Not when it's a picture of one.
const FUSION_OBJECT_PATTERN = /\b(create|make|generate|build|design|sculpt|print)\b.{0,40}\b(bust|statue|statuette|figurine|sculpture|miniature|action figure)s?\b/i;
function fusionTriggered(message: string): boolean {
  return FUSION_TRIGGER_PATTERN.test(message) || (FUSION_OBJECT_PATTERN.test(message) && !IMAGE_GEN_TRIGGER_PATTERN.test(message));
}

// Restyling an attached photo via SDXL img2img — "make this look like a
// watercolor painting", "turn this into anime style", "make it darker and
// moodier". First-pass wording, several named sub-patterns OR'd together
// (same convention as the mesh-edit patterns) rather than one dense regex,
// so each phrasing shape can be retuned independently once live use turns
// up a miss — exactly what happened to ENROLL_FACE_TRIGGER_PATTERN before
// it grew past its first "as X" construction.
const IMAGE_EDIT_TRIGGER_PATTERN = /\b((make|turn|edit|convert) (this|it)( photo| image| picture)?\s*(to\s+)?(look like|into)|(restyle|reimagine|redo|edit) (this|it)( photo| image| picture)? as|in the style of|as an? (watercolor|oil painting|painting|sketch|cartoon|anime|pixel art|comic|impressionist|pencil drawing)|make (this|it)( photo| image| picture)? (darker|brighter|moodier|lighter|warmer|cooler|more (vibrant|dramatic|vintage|cinematic|dreamy)|black and white|monochrome|sepia))\b/i;
// Computed before wantsModification/looksLikeFusionRequest exist as
// variables (see below), so this can't reference looksLikeFusionRequest —
// carries its own self-contained 3D-vocabulary exclusion instead, mirroring
// looksLikeImageFusionRequest's own !SHAPE_WORD_PATTERN guard. Without
// this, "turn this into a 3d model" would get misrouted to SDXL restyling
// instead of falling through to the actual image-to-3D pipeline.
// A picture from Noah's own camera: "take a picture", "send me a photo of the
// room", "show me the camera". An action, so it needs these words AND the 4B's
// CAMERA label ("send me a picture of a cat" is IMAGE or SEARCH, not this).
const SNAPSHOT_TRIGGER_PATTERN = /\b((take|snap|grab|get|send( me)?|show me) (me )?(a |another |one more )?(quick |new )?(picture|photo|pic|snapshot|snap|selfie)\b|(picture|photo|pic|snapshot) (from|through|with|on|of) (the |your |my )?(camera|webcam)|show me (the |your )?(camera|webcam|room)\b|show me what (you|the camera|the webcam) (can )?sees?)/i;
// Wording that can only mean Noah's own camera ("take a picture", "a photo of
// the room", "a picture from the webcam"). The 4B sometimes files these under
// IMAGE, so with this wording IMAGE counts as well.
const CAMERA_PICTURE_EXPLICIT_PATTERN = /^\s*((please|can you|could you|will you|noah),?\s+)*(take|snap) (me )?(a |another )?(quick )?(picture|photo|pic|snapshot|selfie)( of (me|us|the room|this room|my desk))?( (please|now|for me))?[.!?]*\s*$|\b(picture|photo|pic|snapshot)\b.{0,20}\b(camera|webcam|the room|this room|my desk)\b/i;
// CAMERA questions about faces keep the quick face-recognition answer; any
// other CAMERA question ("what am I holding?") gets a picture looked at.
const CAMERA_WHO_PATTERN = /\b(who|whom|whose|recogni[sz]e|anyone|anybody|someone|somebody|see me|spot me)\b/i;
// Only used when the 4B can't be asked.
const CAMERA_LOOK_PATTERN = /\b(what am i (holding|wearing|doing)|how do i look|(have a |take a )?look at (me|this|my)|describe what you see|what (do|can) you see)\b/i;

const IMAGE_EDIT_3D_EXCLUDE_PATTERN =/\b(3d models?|3d shapes?|cad models?|mesh|\.stl|\.glb|printable)\b/i;

// The reply text / registry subject — a short human-readable label, e.g.
// "a watercolor painting" or "darker and moodier". Handles both the
// style-tail constructions ("look like X" / "as X") and the mood-adjective
// construction ("make it X"), which don't share a common tail shape. Falls
// back the same way extractImageGenPrompt does when nothing usable is found.
function extractImageEditSubject(message: string): string {
  const styleMatch = message.match(/\b(?:look like|into|as|in the style of)\s+(.+)$/i);
  if (styleMatch) return styleMatch[1].replace(/[?.!]+$/, "").trim() || "the restyled photo";
  const moodMatch = message.match(/\bmake (?:this|it)(?: photo| image| picture)?\s+(.+)$/i);
  if (moodMatch) return moodMatch[1].replace(/[?.!]+$/, "").trim() || "the restyled photo";
  return "the restyled photo";
}

// Confirmed live, not assumed: a bare style name alone ("a watercolor
// painting") does NOT reliably push SDXL img2img away from the input
// photo's own photographic prior — neither higher strength, nor a
// negative-prompt push against realism, nor generic quality boosters
// ("highly detailed") produced a visible effect in testing. Only concrete
// medium/texture language did (soft brushstrokes, visible paint texture,
// etc.). This maps each style/mood keyword IMAGE_EDIT_TRIGGER_PATTERN
// recognizes to language confirmed to actually work. Multiple matches (e.g.
// "darker and moodier") are combined rather than picking just one.
const IMAGE_EDIT_STYLE_EXPANSIONS: Record<string, string> = {
  "watercolor": "watercolor painting, soft brushstrokes, visible paint texture, color bleeding, artistic",
  "oil painting": "oil painting, thick visible brushstrokes, canvas texture, painterly",
  "painting": "painting, visible brushstrokes, painterly texture, artistic",
  "sketch": "pencil sketch, hand-drawn linework, cross-hatching, sketchbook style",
  "pencil drawing": "pencil drawing, graphite shading, hand-drawn linework",
  "cartoon": "cartoon illustration, bold outlines, flat cel-shaded colors, stylized",
  "anime": "anime illustration, cel-shaded, clean linework, vibrant anime art style",
  "pixel art": "pixel art, blocky pixels, limited color palette, retro game art style",
  "comic": "comic book illustration, bold ink outlines, halftone shading",
  "impressionist": "impressionist painting, loose visible brushstrokes, soft color blending",
  "darker": "darker, dramatic low-key lighting, deep shadows, dark moody background",
  "moodier": "moody atmosphere, dramatic shadows, dark desaturated tones",
  "brighter": "bright even lighting, airy, high-key lighting",
  "lighter": "lighter tones, soft bright lighting",
  "warmer": "warm golden lighting, amber tones",
  "cooler": "cool blue-toned lighting, cold color grading",
  "vibrant": "vibrant saturated colors, punchy contrast",
  "dramatic": "dramatic lighting, strong shadows, cinematic contrast",
  "vintage": "vintage film photo, faded colors, film grain, retro color grading",
  "cinematic": "cinematic lighting, film color grading, dramatic composition",
  "dreamy": "dreamy soft focus, glowing light, ethereal atmosphere",
  "black and white": "black and white, monochrome, high contrast grayscale",
  "monochrome": "monochrome, single-tone color grading",
  "sepia": "sepia tone, warm brown vintage color grading"
};

// The actual SDXL prompt — deliberately different from the cosmetic
// subject above. Looks up every matching keyword against the combined
// subject+message text and concatenates their expansions; an unrecognized
// style/mood word (not in the table above) falls back to a best-effort
// generic descriptor, which testing showed is meaningfully weaker than a
// table hit but still better than the bare phrase alone.
function buildImageEditPrompt(message: string, subject: string): string {
  const haystack = `${subject} ${message}`.toLowerCase();
  const matches = Object.entries(IMAGE_EDIT_STYLE_EXPANSIONS)
    .filter(([keyword]) => haystack.includes(keyword))
    .map(([, expansion]) => expansion);
  return matches.length > 0
    ? matches.join(", ")
    : `${subject}, distinct art style, visible medium texture, strong stylistic rendering`;
}

// Pulls the descriptive part out of an image-generation request.
// Deliberately simpler than extractFusionSubject: image prompts are
// free-form ("a cyberpunk city at night, neon lights, rain") rather than a
// short named subject, so the full "of ..." tail is kept as-is and used
// directly as both the SDXL prompt and the registry/reply subject — no
// size-clause or 3d-model trigger-word stripping needed since none of that
// vocabulary applies here.
function extractImageGenPrompt(message: string): string {
  const ofMatch = message.match(/\bof\s+(?:a|an|the)\s+(.+)$/i) ?? message.match(/\bof\s+(.+)$/i);
  const raw = ofMatch ? ofMatch[1] : message.replace(IMAGE_GEN_TRIGGER_PATTERN, "").trim();
  return raw.replace(/[?.!]+$/, "").trim() || "the requested scene";
}

// Extracts plain text from an uploaded document. PDF/DOCX libraries are
// require()'d lazily inside here rather than imported at module load,
// simply so this file doesn't pay their load cost unless a document is
// actually attached.
async function extractDocumentText(base64: string, mimeType: string, fileName: string): Promise<string> {
  const buffer = Buffer.from(base64, "base64");
  const ext = path.extname(fileName).toLowerCase();

  if (mimeType === "application/pdf" || ext === ".pdf") {
    // pdf-parse v2's API is class-based (new PDFParse({data}).getText()),
    // not the plain callable-function API older v1 examples show —
    // confirmed directly against the installed version (2.4.5).
    const { PDFParse } = require("pdf-parse");
    const parser = new PDFParse({ data: buffer });
    const result = await parser.getText();
    await parser.destroy();
    return result.text;
  }
  if (ext === ".docx" || mimeType.includes("officedocument.wordprocessingml")) {
    const mammoth = require("mammoth");
    return (await mammoth.extractRawText({ buffer })).value;
  }
  return buffer.toString("utf8"); // .txt / .md / anything else
}

// Rejects absurdly large uploads outright rather than silently generating
// hundreds of embedding calls for something that was probably attached by
// mistake — roughly the length of a long novel.
const MAX_DOCUMENT_CHARS = 600000;

// Simple paragraph-aware greedy packing, not a tokenizer — good enough for
// chunk boundaries that roughly track topic shifts, without pulling in a
// tokenizing dependency for it. CHUNK_OVERLAP carries a little of the
// previous chunk forward so a fact split across a chunk boundary isn't
// lost to retrieval entirely.
const CHUNK_SIZE = 1200;
const CHUNK_OVERLAP = 150;

function chunkText(text: string): string[] {
  const paragraphs = text.replace(/\r\n/g, "\n").split(/\n{2,}/).map(p => p.trim()).filter(Boolean);
  const chunks: string[] = [];
  let current = "";

  for (const para of paragraphs) {
    if (para.length > CHUNK_SIZE) {
      if (current) { chunks.push(current); current = ""; }
      for (let i = 0; i < para.length; i += CHUNK_SIZE - CHUNK_OVERLAP) {
        chunks.push(para.slice(i, i + CHUNK_SIZE));
      }
      continue;
    }
    if (current && (current.length + para.length + 2) > CHUNK_SIZE) {
      chunks.push(current);
      current = current.slice(-CHUNK_OVERLAP) + "\n\n" + para;
    } else {
      current = current ? current + "\n\n" + para : para;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

// Mirrors callOllama's shape but hits Ollama's separate /api/embeddings
// endpoint (not /api/generate) with the embedding model rather than a chat
// model.
async function getEmbedding(text: string): Promise<number[]> {
  const res = await fetch(EMBEDDINGS_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBEDDING_MODEL, prompt: text })
  });
  if (!res.ok) {
    throw new Error(`Embedding request failed: ${res.status} ${await res.text().catch(() => "")}`);
  }
  const data = await res.json();
  return data.embedding;
}

// --- Search by meaning (recall.ts) ---
// "What did I tell you about my job?" finds a chat that only said "work". The
// embedding model picks the nearest exchanges, then the chat model keeps the
// ones that really are about it (nearness alone can't tell: an unrelated
// question still has a "nearest" chat).
const RECALL_INDEX_FILE = "memories/recall-index.json"; // numbers only; git-ignored
// Questions about the past, and old "I have no record" replies, would only
// crowd out the talk they're asking about.
const PAST_QUESTION_PATTERN = /\b(?:what|when) did (?:i|we|you)\b|\b(?:did|have|do) (?:i|we|you)\b[^.?!]{0,20}\b(?:tell|told|mention(?:ed)?|say|said|talk(?:ed)?|speak|spoke|discuss(?:ed)?|remember)\b|\bwhat were we (?:talking|discussing)\b/i;
const recall = createRecall({
  file: RECALL_INDEX_FILE,
  model: EMBEDDING_MODEL,
  embed: async texts => {
    const res = await fetch(EMBEDDINGS_URL.replace(/\/api\/embeddings$/, "/api/embed"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: EMBEDDING_MODEL, input: texts }),
      signal: AbortSignal.timeout(60000),
    });
    if (!res.ok) throw new Error(`embedding failed: HTTP ${res.status} ${await res.text().catch(() => "")}`.trim());
    return (await res.json() as { embeddings: number[][] }).embeddings;
  },
  skip: line => line.startsWith("User")
    ? RECALL_TRIGGER_PATTERN.test(line) || (PAST_QUESTION_PATTERN.test(line) && /\?\s*$/.test(line))
    : STALE_NO_MEMORY_REPLY_PATTERN.test(line),
});

// Every archived conversation, plus the part of this one that's too old to be
// in the prompt any more (it gets the last 20 lines).
function recallSessions(channel: "telegram" | null = null): { date: string; lines: string[] }[] {
  const archived = listArchiveFiles().map(f => loadArchive(f)).filter((s): s is ArchivedSession => s !== null)
    .map(s => ({ date: s.archivedAt, lines: s.messages }));
  const all = [...archived, { date: toLocalISOString(new Date()), lines: conversationHistory.slice(0, -20) }];
  return channel ? all.map(s => ({ ...s, lines: s.lines.filter(l => l.includes("(Telegram)")) })) : all;
}

async function recallByMeaning(question: string, channel: "telegram" | null) {
  const raw = await callOllamaModel(recallSubjectPrompt(question), 16, CHAT_MODEL, 30000, 0);
  const subject = raw.trim().split("\n")[0].replace(/^["']+|["'.?]+$/g, "").trim();
  if (!subject || /^none$/i.test(subject)) return { subject: "", found: [] };
  const nearest = await recall.search(subject, recallSessions(channel), { floor: 0.3, margin: 1, max: 10 });
  if (nearest.length === 0) return { subject, found: [] };
  const verdict = await callOllamaModel(recallFilterPrompt(subject, nearest.map(n => n.lines.join(" | ").slice(0, 500))), 30, CHAT_MODEL, 30000, 0);
  const picked = [...new Set((verdict.match(/\d+/g) ?? []).map(Number))].filter(n => n >= 1 && n <= nearest.length).sort((a, b) => a - b);
  console.log(`[recall] by meaning: "${subject}" — ${picked.length} of the ${nearest.length} nearest exchanges are about it`);
  // a common subject can match them all: the six closest are plenty
  const best = picked.map(n => nearest[n - 1]).sort((a, b) => b.score - a.score).slice(0, 6);
  return { subject, found: best.sort((a, b) => a.date.localeCompare(b.date)) };
}

// Index in the background after start-up, so the first question doesn't wait
// for it. Without the embedding model, recall goes by words as before.
setTimeout(() => {
  recall.index(recallSessions())
    .then(r => console.log(`[recall] index ready: ${r.total} exchanges (${r.added} new, ${r.removed} dropped)`))
    .catch(err => console.log(`[recall] search by meaning unavailable: ${err.message} (run "ollama pull ${EMBEDDING_MODEL}")`));
}, 20000).unref();

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

interface DocumentEntry {
  id: string;
  fileName: string;
  chunks: { text: string; embedding: number[] }[];
  createdAt: string;
}

// In-memory only, deliberately not written to disk — the source file the
// user attached still exists untouched on their machine, so re-attaching
// after a restart is cheap. Unlike conversationHistory (irreplaceable),
// there's no real data-loss case to protect against here.
const documentStore = new Map<string, DocumentEntry>();
// Soft cap on how many documents stay active in memory at once — same
// "prune oldest" idea as MAX_UNSAVED_MODELS, just against a Map instead of
// a JSON-backed index.
const MAX_ACTIVE_DOCUMENTS = 5;

// Brute-force cosine similarity over a document's chunks — this is a
// single-user local app with at most a few hundred chunks per document, so
// a real vector database would be pure overhead for no measurable benefit.
async function retrieveRelevantChunks(documentId: string, query: string, topK: number = 5): Promise<string[]> {
  const doc = documentStore.get(documentId);
  if (!doc) return [];
  const queryEmbedding = await getEmbedding(query);
  return doc.chunks
    .map(c => ({ text: c.text, score: cosineSimilarity(queryEmbedding, c.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map(c => c.text);
}

// Looks for a "<number> <unit>" size mention (e.g. "5cm", "2 inches", "10mm
// tall") and converts it to centimeters — the unit the Fusion import step
// already treats the generated mesh's raw output numbers as. Requires the unit to
// immediately follow a digit, so ordinary words like "fox in fusion 360"
// (which contains "in") don't false-positive.
const SIZE_PATTERN = /(\d+(?:\.\d+)?)\s?(millimeters?|mm|centimeters?|cm|meters?|m\b|inches?|in\b|feet|ft\b)/i;

function extractTargetSizeCm(message: string): number | null {
  const match = message.match(SIZE_PATTERN);
  if (!match) return null;
  const value = parseFloat(match[1]);
  const unit = match[2].toLowerCase();
  if (unit.startsWith("mm") || unit.startsWith("millimet")) return value / 10;
  if (unit.startsWith("cm") || unit.startsWith("centimet")) return value;
  if (unit === "m" || unit.startsWith("meter")) return value * 100;
  if (unit.startsWith("in")) return value * 2.54;
  if (unit.startsWith("ft") || unit.startsWith("feet")) return value * 30.48;
  return null;
}

// Vague scale phrasing has no exact factor, so these are reasoned
// defaults, not measurements — "a bit" implies a smaller nudge than a
// bare "bigger"/"smaller". An explicit number ("2x", "by 50%") always
// wins over a vague word when both could apply.
function extractScaleFactor(message: string): number | null {
  const explicitMultiplier = message.match(/(\d+(?:\.\d+)?)\s*(x|times)\b/i);
  if (explicitMultiplier) return parseFloat(explicitMultiplier[1]);

  const byPercent = message.match(/by\s+(\d+(?:\.\d+)?)\s*%/i);
  if (byPercent) {
    const delta = parseFloat(byPercent[1]) / 100;
    return /smaller/i.test(message) ? 1 - delta : 1 + delta;
  }

  if (/twice|double/i.test(message)) return 2.0;
  if (/half/i.test(message)) return 0.5;
  if (/\bbit\b.*bigger|bigger.*\bbit\b|\bbit\b.*larger|larger.*\bbit\b/i.test(message)) return 1.2;
  if (/\bbit\b.*smaller|smaller.*\bbit\b/i.test(message)) return 0.8;
  if (/bigger|larger/i.test(message)) return 1.5;
  if (/smaller/i.test(message)) return 0.67;
  return null;
}

function extractMirrorAxis(message: string): "x" | "y" | "z" {
  if (/vertical|top[\s-]?to[\s-]?bottom|up[\s-]?down/i.test(message)) return "y";
  if (/depth|front[\s-]?to[\s-]?back/i.test(message)) return "z";
  // Left-right is both the default and the most common request — mirror
  // patterns like "flip it"/"mirror it" alone give no axis hint at all.
  return "x";
}

// Confirmed live: real phrasing for face enrollment varies a lot more than
// a single "remember this face AS X" construction covers — "name is X",
// "this is X", "it's X", "called X" are all natural ways to say the same
// thing, and a request phrased that way was silently swallowed by plain
// chat before (the model just improvised a friendly-sounding
// acknowledgment without ever actually calling /enroll). Tries each
// construction in turn and returns the first name found; capped at two
// words (first + last name) to limit how much of a run-on sentence a
// missing comma could pull in.
function extractEnrollName(message: string): string | null {
  const NAME = "([A-Za-z][A-Za-z'-]*(?:\\s+[A-Za-z][A-Za-z'-]*){0,1})";
  const patterns = [
    new RegExp(`\\bas\\s+${NAME}`, "i"),
    new RegExp(`\\bname(?:'s| is)\\s+${NAME}`, "i"),
    new RegExp(`\\b(?:this is|it'?s|it is|he'?s|he is|she'?s|she is)\\s+${NAME}`, "i"),
    new RegExp(`\\bcalled\\s+${NAME}`, "i")
  ];
  for (const pattern of patterns) {
    const match = message.match(pattern);
    if (match) return match[1].trim();
  }
  return null;
}

// --- Face enrolment & management by chat ---

// The owner's name from memory.json ("Noel"), for "scan my face".
function ownerName(): string | null {
  try {
    const owner = JSON.parse(loadMemory())?.owner;
    return typeof owner === "string" && owner.trim() ? owner.trim() : null;
  } catch {
    return null;
  }
}

const SELF = "@self";
const NOT_A_PERSON =/^(i|me|you|we|they|it|noah|the|a|an|this|that|okay|ok|yes|no|fine|good|great|nice|right|done|true|nothing|everyone|someone|nobody|today|tomorrow|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday)$/i;
const tidyName = (name: string) => name.trim().split(/\s+/).map(w => w[0].toUpperCase() + w.slice(1)).join(" ");

// "scan my face" / "remember Sarah's face" / "enrol me" / "add more samples
// of me" — enrolment from the live camera (or from an attached photo, if
// there is one). Returns who to enrol: a name, "?" for "her/his/their face"
// with no name given, SELF for "my face" / "me" (whoever is talking — see
// resolveSpeaker), or null if it isn't a face-scan request.
function liveEnrollTarget(message: string): string | null {
  if (NOT_A_REQUEST.test(message)) return null;
  // "scan my face for a 3D print" is a 3D job, not face recognition.
  if (/\b(3d|mesh|model|print(ing|er)?|stl|bust|sculpt\w*|fusion)\b/i.test(message)) return null;
  let m = message.match(/\b(?:scan|remember|learn|enrol+|register|memori[sz]e|save|rescan|re-scan|redo)\s+(?:(my|his|her|their)|([a-z][\w'-]*(?:\s[A-Z][\w'-]*)?)'s)\s+face\b/i);
  if (m) {
    if (m[1]) return m[1].toLowerCase() === "my" ? SELF : (extractEnrollName(message) ?? "?");
    if (!NOT_A_PERSON.test(m[2])) return tidyName(m[2]);
  }
  if (/\benrol+\s+me\b|\b(?:do|start|run)\s+(?:a\s+|my\s+)?face\s+scan\b/i.test(message)) return SELF;
  m = message.match(/\b(?:add|take|get)\s+(?:some\s+)?more\s+(?:face\s+)?(?:samples|photos|pictures|scans)\s+(?:of|for)\s+(me|my face|[a-z][\w'-]*)/i);
  if (m) return /^(me|my face)$/i.test(m[1]) ? SELF : NOT_A_PERSON.test(m[1]) ? null : tidyName(m[1]);
  m = message.match(/\b(?:improve|update|redo)\s+(?:(my)|([a-z][\w'-]*)'s)\s+face\s+(?:scan|recognition|enrol+ment)/i);
  if (m) return m[1] ? SELF : NOT_A_PERSON.test(m[2]) ? null : tidyName(m[2]);
  return null;
}

// "That's Sarah" / "this is my friend Sarah" / "her name is Sarah" right
// after Noah saw someone he doesn't know. The name must be capitalised (as
// typed or transcribed), so "that's great" / "it's fine" don't count.
function strangerName(message: string): string | null {
  const m = message.match(/\b(?:[Tt]hat'?s|[Tt]hat is|[Tt]his is|[Ii]t'?s|[Ii]t is|[Mm]eet|(?:[Hh]is|[Hh]er|[Tt]heir) name(?:'s| is))\s+(?:(?:my|our)\s+(?:[a-z]+\s+){0,2})?([A-Z][a-z-]+(?:\s[A-Z][a-z-]+)?)(?=\s*(?:[.!?,]|$)|\s+(?:from|who|and|my|our|she|he|they)\b)/);
  if (!m || NOT_A_PERSON.test(m[1].split(" ")[0])) return null;
  return m[1];
}

const FACE_LIST_PATTERN = /\b(whose faces|which faces|what faces|who (can|do) you recogni[sz]e|(list|show me|tell me)( all)? (the )?(faces|people) you (know|recogni[sz]e)|faces (do|have) you (know|saved|got|enrolled)|who('s| is) (enrolled|in face recognition))\b|^\s*who do you know\??\s*$/i;

// "forget Sarah's face" / "delete my face" / "remove Joshua from face recognition"
function faceToForget(message: string): string | null {
  if (NOT_A_REQUEST.test(message)) return null;
  const m = message.match(/\b(?:forget|delete|remove|erase|wipe)\s+(?:(my)|([a-z][\w'-]*(?:\s[A-Z][\w'-]*)?)'s)\s+face\b/i)
    ?? message.match(/\b(?:forget|delete|remove|erase|wipe)\s+()([a-z][\w'-]*)\s+from\s+(?:face recognition|your faces|the faces|facial recognition)\b/i);
  if (!m) return null;
  if (m[1]) return SELF;
  return NOT_A_PERSON.test(m[2]) ? null : tidyName(m[2]);
}

async function visionFetch(pathname: string, init?: RequestInit, timeoutMs = 4000): Promise<{ ok: boolean; status: number; data: any }> {
  const res = await fetch(`${VISION_SERVICE_URL}${pathname}`, { ...init, signal: AbortSignal.timeout(timeoutMs) });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

// "scan my cat's face" / "scan Cheesestring's face" (a pet Noah knows from
// memory) — the face model only finds human faces, so a scan would just
// run until it timed out. Returns the pet's name ("" if unnamed), or null.
const ANIMAL_FACE_PATTERN = /\b(cat|dog|pet|kitten|kitty|puppy|animal)(?:'s|s'?)?\s+face|\b(?:scan|enrol+|remember|learn)\s+(?:my|the|our|this|that)\s+(?:cat|dog|pet|kitten|kitty|puppy)\b/i;
function petFaceRequest(message: string, target: string | null): string | null {
  const squash = (s: string) => s.toLowerCase().replace(/[^a-z]/g, "");
  try {
    const facts = JSON.parse(loadMemory())?.facts ?? {};
    for (const [key, value] of Object.entries(facts)) {
      if (!/(cat|dog|pet|kitten|puppy|rabbit|hamster|horse|bird|fish)/i.test(key) || typeof value !== "string") continue;
      // "cheese strings face" (as transcribed) squashes to "cheesestringsface".
      if ((target && squash(target) === squash(value)) || new RegExp(`${squash(value)}s?face`).test(squash(message))) return value;
    }
  } catch {
    // no memory — fall back to the wording
  }
  return ANIMAL_FACE_PATTERN.test(message) ? "" : null;
}

// A name as already enrolled: same name in any case, or a short form of
// exactly one enrolled name ("Josh" -> "Joshua"). Otherwise the name as given.
function resolveKnownName(name: string): string {
  const lower = name.toLowerCase();
  const names = enrolledFaces().map(f => f.name);
  const exact = names.find(n => n.toLowerCase() === lower);
  if (exact) return exact;
  const longer = names.filter(n => lower.length >= 3 && n.toLowerCase().startsWith(lower));
  return longer.length === 1 ? longer[0] : tidyName(name);
}

// "This is Joshua, scan my face" / "I'm Josh" / "my name is Sarah" — the
// speaker naming themselves. Capitalised (as typed or transcribed) so
// "I'm going to..." / "it's fine" don't count.
function selfIntroName(message: string): string | null {
  const m = message.match(/\b(?:[Tt]his is|[Ii]t'?s|[Ii]t is|[Ii]'?m|[Ii] am|[Mm]y name(?:'s| is))\s+([A-Z][a-z-]+)\b(?!')/);
  return m && !NOT_A_PERSON.test(m[1]) ? m[1] : null;
}

// --- Voices: who's speaking ---
// The speech service works out who spoke each mic recording (a "voiceprint",
// see speech/voiceprint.py) and hands back a clip id with the transcript. The
// page then sends that transcript as an ordinary chat message, so the clip is
// held here until the matching message arrives (same words, soon after).
interface VoiceClip {
  text: string;
  clipId: string;
  seconds: number;
  // name only when the match is confident; best is the closest voice either way
  speaker: { name: string | null; best: string | null; score: number; known_voices: number };
  at: number;
}
let lastVoiceClip: VoiceClip | null = null;
// The last thing transcribed from the mic, even when it was too short to say
// who spoke (so there's no voice clip): lets a typed-only command like an admin
// PIN be refused when it was actually said aloud.
let lastTranscript: { text: string; at: number } | null = null;
function wasSpokenAloud(message: string): boolean {
  return !!lastTranscript && Date.now() - lastTranscript.at <= VOICE_CLIP_FRESH_MS && sameWords(lastTranscript.text, message);
}
const VOICE_CLIP_FRESH_MS = 2 * 60 * 1000;
const sameWords = (a: string, b: string) => a.trim().toLowerCase().replace(/\s+/g, " ") === b.trim().toLowerCase().replace(/\s+/g, " ");

function takeVoiceClip(message: string): VoiceClip | null {
  const clip = lastVoiceClip;
  lastVoiceClip = null;
  return clip && Date.now() - clip.at <= VOICE_CLIP_FRESH_MS && sameWords(clip.text, message) ? clip : null;
}

async function speechFetch(pathname: string, init?: RequestInit, timeoutMs = 4000): Promise<{ ok: boolean; status: number; data: any }> {
  const res = await fetch(`${SPEECH_SERVICE_URL}${pathname}`, { ...init, signal: AbortSignal.timeout(timeoutMs) });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}
const jsonPost = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

interface KnownVoice { name: string; samples: number; seconds: number; taught: number; learned: number }
// null = the speech service isn't reachable; available false = no speaker model downloaded.
async function knownVoices(): Promise<{ available: boolean; people: KnownVoice[] } | null> {
  try {
    const r = await speechFetch("/voiceprints");
    return r.ok ? r.data : null;
  } catch {
    return null;
  }
}

// "Learn my voice": the next few recordings are taught to this person until
// there's about this much speech.
let pendingVoiceEnrollment: { name: string; seconds: number; samples: number; createdAt: number } | null = null;
let pendingVoiceForget: { name: string; createdAt: number } | null = null;
const VOICE_ENROLL_TARGET_SECONDS = 20;
const VOICE_ENROLL_EXPIRY_MS = 5 * 60 * 1000;

// A voice command while the camera can see exactly one known person, and
// only them, is a free lesson in what that person sounds like. The speech
// service refuses it if the voice doesn't fit (it sounds like someone else, or
// nothing like the person already learned), so someone talking off-camera or
// a TV can't teach Noah the wrong voice. Quietly does nothing if the camera's
// off, the latest frame had zero or several faces, or it's gone stale.
const VOICE_LEARN_MAX_FRAME_AGE_SECONDS = 5;
async function learnVoiceFromCamera(clip: VoiceClip): Promise<void> {
  if (!isVisionEnabled()) return;
  try {
    const r = await visionFetch("/status", undefined, 1500);
    const tick = r.ok ? r.data?.tick : null;
    const who = tick?.identity;
    if (!tick || tick.age > VOICE_LEARN_MAX_FRAME_AGE_SECONDS || tick.faces !== 1) return;
    if (!who || who === "unknown" || who !== r.data.identity) return;
    if (clip.speaker.name && clip.speaker.name.toLowerCase() !== who.toLowerCase()) {
      console.log(`[voice] Camera sees ${who} but the voice sounds like ${clip.speaker.name} — not learning from it.`);
      return;
    }
    const learned = await speechFetch("/voiceprints/learn", jsonPost({ clip_id: clip.clipId, name: who, source: "camera" }));
    console.log(learned.data?.learned
      ? `[voice] Learned ${who}'s voice from the camera (${learned.data.samples} samples).`
      : `[voice] Not learning from this clip of ${who}: ${learned.data?.reason ?? learned.data?.detail ?? "unknown reason"}`);
  } catch (err: any) {
    console.log(`[voice] Camera learning skipped: ${err.message}`);
  }
}

// --- Admin ---
// The owner is the admin. Only the admin can have Noah name who he has
// enrolled (faces and voices), forget or enrol other people, or change his own
// personality and files. Everyone else can still chat, ask for facts, add to
// their own face and voice, and have him remember things about themselves.
//
// Admin is whoever Noah recognises as the owner: a message from the owner's
// Telegram chat, the owner's voice, or the camera seeing the owner. When none
// of those apply, a typed PIN unlocks it for a while. Face and voice are soft
// evidence (a photo or a recording can fool them), so this is a convenience,
// not a lock on anything dangerous.
const ADMIN_FILE = "admin.json"; // { salt, hash } of the PIN; git-ignored
const ADMIN_UNLOCK_MS = 15 * 60 * 1000;
const ADMIN_MAX_TRIES = 5;
const ADMIN_LOCKOUT_MS = 5 * 60 * 1000;
const ADMIN_MAX_FRAME_AGE_SECONDS = 5;
let adminUnlockedUntil = 0;
let adminBadTries = 0;
let adminLockedUntil = 0;

function loadAdminPin(): { salt: string; hash: string } | null {
  try {
    const saved = JSON.parse(fs.readFileSync(ADMIN_FILE, "utf8"));
    return typeof saved?.salt === "string" && typeof saved?.hash === "string" ? saved : null;
  } catch {
    return null;
  }
}

function saveAdminPin(pin: string | null): void {
  if (pin === null) {
    try { fs.unlinkSync(ADMIN_FILE); } catch { /* none set */ }
    return;
  }
  const salt = randomBytes(16).toString("hex");
  writeFileSafely(ADMIN_FILE, JSON.stringify({ salt, hash: scryptSync(pin, salt, 32).toString("hex") }));
}

function adminPinMatches(pin: string): boolean {
  const saved = loadAdminPin();
  if (!saved) return false;
  const given = scryptSync(pin, saved.salt, 32);
  const wanted = Buffer.from(saved.hash, "hex");
  return given.length === wanted.length && timingSafeEqual(given, wanted);
}

type AdminHow = "telegram" | "voice" | "face" | "pin" | "open";

async function adminCheck(channel: string | undefined, voiceClip: VoiceClip | null): Promise<{ admin: boolean; how: AdminHow | null }> {
  if (channel === "telegram") return { admin: true, how: "telegram" };
  const owner = ownerName();
  if (!owner) return { admin: true, how: "open" };
  const isOwnerName = (name: string) => name.toLowerCase() === owner.toLowerCase();

  // Someone else's recognised voice settles it, even inside a PIN window.
  const heard = voiceClip?.speaker.name ?? null;
  if (heard) return isOwnerName(heard) ? { admin: true, how: "voice" } : { admin: false, how: null };

  if (isVisionEnabled()) {
    try {
      const r = await visionFetch("/status", undefined, 1500);
      const who = r.ok ? r.data?.identity : null;
      const tick = r.ok ? r.data?.tick : null;
      if (typeof who === "string" && isOwnerName(who) && (!tick || tick.age <= ADMIN_MAX_FRAME_AGE_SECONDS)) {
        return { admin: true, how: "face" };
      }
    } catch {
      // camera off or service down: fall through to the PIN
    }
  }

  if (Date.now() < adminUnlockedUntil) return { admin: true, how: "pin" };

  // Nothing is set up to recognise the owner yet (no PIN, face or voice):
  // behave as before rather than lock everyone out of a fresh install.
  if (!loadAdminPin() && !enrolledFaces().some(f => isOwnerName(f.name))) {
    const voices = await knownVoices();
    if (!voices?.people.some(p => isOwnerName(p.name))) return { admin: true, how: "open" };
  }
  return { admin: false, how: null };
}

function adminDeniedReply(what: string): string {
  return `${what} is something I only do for the owner, and I can't tell it's them asking. ` +
    (loadAdminPin()
      ? `If it's you, type "unlock" followed by your PIN, or look at the camera or speak to me so I can recognise you.`
      : `There's no admin PIN set yet; once I recognise the owner, they can say "set admin pin" with 4 to 12 digits.`);
}

type AdminCommand = { kind: "unlock" | "set"; pin: string } | { kind: "remove" | "lock" | "set-help" };

// PIN commands are handled before anything is logged, saved to the chat
// history or shown to a model, so the digits never end up in any of them.
function parseAdminCommand(message: string): AdminCommand | null {
  const m = message.trim();
  let x = m.match(/^(?:admin\s+)?unlock\b[^\d\n]{0,25}(\d{4,12})\s*[.!]?$/i) ?? m.match(/^pin\s*:?\s*(\d{4,12})\s*[.!]?$/i);
  if (x) return { kind: "unlock", pin: x[1] };
  x = m.match(/\b(?:set|change|new)\b[^\d\n]{0,30}\badmin\s+pin\b[^\d\n]{0,12}(\d{4,12})\b/i);
  if (x) return { kind: "set", pin: x[1] };
  if (/\b(?:set|change|new)\b[^\n]{0,30}\badmin\s+pin\b/i.test(m)) return { kind: "set-help" };
  if (/^(?:please\s+)?(?:remove|delete|clear)\s+(?:my\s+|the\s+)?admin\s+pin\b/i.test(m)) return { kind: "remove" };
  if (/^(?:admin\s+lock|lock\s+admin|lock\s+noah)\b/i.test(m)) return { kind: "lock" };
  return null;
}

async function runAdminCommand(cmd: AdminCommand, channel: string | undefined, spoken: boolean): Promise<string> {
  const now = Date.now();
  if ("pin" in cmd) {
    if (spoken) return "Type your PIN rather than saying it, since anyone nearby could hear it. I never save it in the chat history.";
    if (channel === "telegram") return "You're already the admin here. Set and use the PIN on the PC instead, since it would stay in this chat.";
  }
  switch (cmd.kind) {
    case "unlock": {
      if (!loadAdminPin()) return `There's no admin PIN yet. Once I recognise you, say "set admin pin" with 4 to 12 digits.`;
      if (now < adminLockedUntil) return `Too many wrong tries. Try again in ${Math.ceil((adminLockedUntil - now) / 60000)} minute(s).`;
      if (adminPinMatches(cmd.pin)) {
        adminBadTries = 0;
        adminUnlockedUntil = now + ADMIN_UNLOCK_MS;
        console.log("[admin] Unlocked with the PIN.");
        return `Admin unlocked for ${ADMIN_UNLOCK_MS / 60000} minutes. Say "admin lock" to lock it sooner.`;
      }
      adminBadTries++;
      console.warn(`[admin] Wrong PIN (${adminBadTries} of ${ADMIN_MAX_TRIES}).`);
      if (adminBadTries >= ADMIN_MAX_TRIES) {
        adminBadTries = 0;
        adminLockedUntil = now + ADMIN_LOCKOUT_MS;
        return `That's not the PIN, and that's too many tries. Locked out for ${ADMIN_LOCKOUT_MS / 60000} minutes.`;
      }
      return `That's not the PIN (${ADMIN_MAX_TRIES - adminBadTries} tries left).`;
    }
    case "set": {
      if (!(await adminCheck(channel, null)).admin) return adminDeniedReply("Setting the admin PIN");
      saveAdminPin(cmd.pin);
      console.log("[admin] PIN set.");
      return `Admin PIN set. I won't repeat it and it isn't saved in the chat history, but it may still be showing in the chat window. Unlock any time with "unlock" and the PIN.`;
    }
    case "set-help":
      return `To set the admin PIN, type "set admin pin" followed by 4 to 12 digits in one message. Typed, not spoken, and only once I recognise you.`;
    case "remove": {
      if (!(await adminCheck(channel, null)).admin) return adminDeniedReply("Removing the admin PIN");
      saveAdminPin(null);
      adminUnlockedUntil = 0;
      console.log("[admin] PIN removed.");
      return "Admin PIN removed. I'll go by your face and voice only.";
    }
    case "lock":
      adminUnlockedUntil = 0;
      return "Admin locked. I'll still recognise you by face or voice.";
  }
}

// "learn my voice" / "learn Sam's voice" / "teach you my voice" / "enrol me by voice".
const VOICE_TEACH_PATTERN = /\b(?:learn|remember|memori[sz]e|enrol+|register|teach|train|save|get to know|record)\b[^.?!]{0,40}?\b(?:(my)|([A-Za-z][\w'-]*(?:\s[A-Z][\w'-]*)?)'s)\s+voice\b(?!\s+(?:settings?|speed|volume|pitch))/i;
// "No, you do have voice recognition, that's why you asked me to talk for 20
// seconds so you can learn my voice" (or "...scan my face so you can recognise
// me"): explaining or arguing about it, not asking for it. The phrase is in
// there, but nothing should start.
const NOT_A_REQUEST = /\bso (?:that )?you can\b|\bthat'?s why\b|\bwhy you\b|\byou (?:asked|told|said|wanted|made|did|were)\b|\byou(?:'ve| already| definitely)\b|\byou have(?! to)\b|\b(?:wasn'?t|was not|didn'?t|did not|am not|i'?m not|not) (?:ask(?:ing|ed)?|tell(?:ing)?|want(?:ing|ed)?|mean(?:ing|t)?) (?:for )?(?:you|him|noah)\b|\b(?:don'?t|do not|never|stop|no need to)\s+(?:(?:want|need) (?:you )?to\s+)?(?:try(?:ing)? to\s+)?(?:learn(?:ing)?|scan(?:ning)?|remember(?:ing)?|memori[sz](?:e|ing)|enrol+(?:ing)?|register(?:ing)?|record(?:ing)?|sav(?:e|ing)|teach(?:ing)?|forget(?:ting)?(?! to\b)|delet(?:e|ing)|remov(?:e|ing)|eras(?:e|ing)|wip(?:e|ing))\b/i;
// The 4B sometimes files a plain statement ("I gave you facial recognition so
// you know who I am") under FACES or VOICES. The canned lists are only for
// questions and commands: no question mark, and not starting like a request.
const REQUEST_START = /^\s*(?:(?:please|hey|ok|okay|noah)[ ,]+)*(?:can|could|would|will|do|does|did|is|are|am|who|whose|what|which|how|where|why|tell|show|list|give|let|learn|scan|remember|forget|enrol|teach|start|stop|delete|remove)\b|^\s*(?:i(?:'d| would)? (?:like|want|wanna|need) to know|i wonder|i was wondering|i'm curious)\b/i;
const isOnlyAStatement = (message: string) => !message.includes("?") && !REQUEST_START.test(message);
const notAskingForAList = (message: string) => NOT_A_REQUEST.test(message) || isOnlyAStatement(message);
function voiceToTeach(message: string): string | null {
  if (NOT_A_REQUEST.test(message)) return null;
  const m = message.match(VOICE_TEACH_PATTERN);
  if (m) {
    if (m[1]) return SELF;
    if (!NOT_A_PERSON.test(m[2])) return tidyName(m[2]);
  }
  return /\b(?:enrol+|register)\s+me\b[^.?!]{0,20}\bvoice\b|\bvoice\s+(?:enrol+ment|training|registration)\b/i.test(message) ? SELF : null;
}
function voiceToForget(message: string): string | null {
  if (NOT_A_REQUEST.test(message)) return null;
  const m = message.match(/\b(?:forget|delete|remove|erase|wipe|unlearn)\b[^.?!]{0,20}?\b(?:(my)|([A-Za-z][\w'-]*(?:\s[A-Z][\w'-]*)?)'s)\s+voice(?:print)?s?\b/i);
  if (!m) return null;
  if (m[1]) return SELF;
  return NOT_A_PERSON.test(m[2]) ? null : tidyName(m[2]);
}
// "whose voices do you know?" / "do you recognise my voice?" / "who's speaking?"
const VOICE_QUESTION_PATTERN = /\b(?:whose|which|what) voices\b|\bvoices (?:do |have )?you (?:know|recogni[sz]e|got|saved|learned)\b|\b(?:do|can) you (?:recogni[sz]e|know|tell)\b[^.?!]{0,25}\bvoice\b|\bwho(?:'s| is) (?:speaking|talking)\b|\bwhose voice\b|\brecogni[sz]e (?:me )?(?:by|from) (?:my )?voice\b/i;

// --- Lessons: what Noah has been taught by being corrected ---
// "No, that's not what I meant" after he sorted a message wrongly. The
// owner's correction is saved (lessons.json) and the most similar lessons go
// into the intent labeller's prompt, so it works from the next message on.
const lessons = lessonStore();
const LESSON_WINDOW_MS = 20 * 60 * 1000; // a correction has to follow the message it's about fairly closely
let lastIntentTurn: { message: string; intent: Intent; at: number } | null = null;

const LABEL_PHRASE: Record<string, string> = {
  CAMERA: "a camera request", FACES: "a face-recognition request", VOICES: "a voice-recognition request", WEATHER: "a weather question",
  NEWS: "a news question", SEARCH: "a web search", RECALL: "a question about our earlier conversations", STATUS: "a question about my own services",
  HARDWARE: "a question about your PC hardware", MODELS: "a question about AI models", IMAGE: "a picture request", "3D": "a 3D request",
  SETTINGS: "a settings change", MEMORY: "something to remember", BIG: "a bigger job", CHAT: "just chat",
};
const phraseFor = (label: string) => LABEL_PHRASE[label] ?? label.toLowerCase();
const shortened = (text: string, max = 80) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);

// "what have you learned from my corrections?" / "forget that lesson". Kept
// narrow: "what lessons can we learn from history?" and "remove the last
// correction in my essay" are about something else.
const LESSON_LIST_PATTERN = /\bfrom (?:my |the )?corrections\b|\b(?:show|list|tell|what are)\b[^.?!]{0,30}\bmy corrections\b|\bcorrections (?:have )?you(?:'ve)? (?:learn(?:ed|t)|saved|got)\b|\blessons (?:have )?i(?:'ve)? (?:taught|given) you\b|\b(?:have i|did i|i(?:'ve| have)) (?:taught|corrected) you\b/i;
const LESSON_FORGET_PATTERN = /\b(?:forget|delete|remove|undo|clear|drop)\s+(?:(?:that|this|the last|last)\s+(?:lesson|correction)|(?:lesson|correction)\s*(?:number\s*|#\s*)?\d{1,3}|all\s+(?:of\s+)?(?:my\s+|the\s+|your\s+)?(?:lessons|corrections)|(?:everything|what) you(?:'ve)? learn(?:ed|t) from (?:my )?corrections|my corrections|your lessons)\b(?!\s+(?:in|on|to|for|of)\b)/i;
function lessonToForget(message: string): "last" | "all" | number | null {
  const m = message.match(LESSON_FORGET_PATTERN);
  if (!m) return null;
  const n = m[0].match(/\d{1,3}/);
  if (n) return Number(n[0]);
  return /\b(?:that|this|last)\s+(?:lesson|correction)\b/i.test(m[0]) ? "last" : "all";
}

// Who "my face" / "me" means: whoever is talking, not always the owner —
// a name they give, else whoever the camera recognises right now, else the
// owner if the camera sees nobody. "?" when it's someone the camera
// doesn't know ("?self": Noah asks their name instead of guessing).
async function resolveSpeaker(message: string, voiceName: string | null = null): Promise<string> {
  const intro = selfIntroName(message);
  if (intro) return resolveKnownName(intro);
  try {
    const r = await visionFetch("/status", undefined, 1500);
    const identity = r.ok ? r.data?.identity : null;
    // A face the camera doesn't know, or nobody in view: a recognised voice
    // is the next best answer.
    if (identity === "unknown") return voiceName ?? "?self";
    if (typeof identity === "string" && identity) return identity;
  } catch {
    // camera off / service down — fall back to the voice, then the owner
  }
  return voiceName ?? ownerName() ?? "?self";
}

// The vision service's error detail as text (it's an object for 409s).
const visionError = (data: any, fallback: string) =>
  typeof data?.detail === "string" ? data.detail : data?.detail?.message ?? fallback;

// "Lock the PC now?" / "Put the PC to sleep?" wait for a yes on the next message (a minute at most).
const SYSTEM_CONFIRM_MS = 60 * 1000;
let pendingSystemConfirm: { cmd: SystemCommand; createdAt: number } | null = null;

// "That face looks like Joshua — save it as Sarah anyway?" and "Forget
// Joshua's face?" wait for a yes on the next message.
let pendingFaceConfirm:
  | { kind: "photo"; name: string; base64: string; mimeType: string; createdAt: number }
  | { kind: "recent"; name: string; createdAt: number }
  | { kind: "forget"; name: string; createdAt: number }
  | { kind: "live"; name: string; lookalike: string | null; createdAt: number }
  | null = null;
// Live scans whose end has already been written into the conversation.
const recordedLiveEnrollments = new Set<string>();

const FACES_FILE = path.join(VISION_SERVICE_DIR, "faces.json");

// Who's enrolled and how many samples each — read straight from the file
// the vision service saves after every change, so it works with the camera off.
function enrolledFaces(): { name: string; samples: number }[] {
  let entries: { name: string }[] = [];
  try { entries = JSON.parse(fs.readFileSync(FACES_FILE, "utf8")); } catch { return []; }
  const counts = new Map<string, number>();
  for (const e of entries) counts.set(e.name, (counts.get(e.name) ?? 0) + 1);
  return [...counts].map(([name, samples]) => ({ name, samples })).sort((a, b) => a.name.localeCompare(b.name));
}

// Through the vision service when it's running (it holds the faces in
// memory and would write a direct edit straight back), else in the file.
async function forgetFace(name: string): Promise<boolean> {
  if (isVisionEnabled()) {
    const r = await visionFetch(`/faces/${encodeURIComponent(name)}`, { method: "DELETE" });
    return r.ok;
  }
  let entries: { name: string }[] = [];
  try { entries = JSON.parse(fs.readFileSync(FACES_FILE, "utf8")); } catch { return false; }
  const kept = entries.filter(e => e.name.toLowerCase() !== name.toLowerCase());
  if (kept.length === entries.length) return false;
  fs.writeFileSync(FACES_FILE, JSON.stringify(kept));
  return true;
}

function extractSimplifyPercent(message: string): number {
  const explicit = message.match(/by\s+(\d+(?:\.\d+)?)\s*%/i);
  if (explicit) return 100 - parseFloat(explicit[1]);
  if (/half/i.test(message)) return 50;
  // No percent mentioned at all — 50% is a reasonable, visible-but-not-
  // destructive default reduction.
  return 50;
}

// Rescales the generated mesh (via trimesh, already installed for
// Hunyuan3D-2) so its largest bounding-box dimension matches the requested
// size, before it ever reaches Fusion — sidesteps relying on Fusion's own
// scale tooling supporting mesh bodies, which isn't clearly documented
// either way. Writes to a separate output file rather than overwriting the
// input: if this step fails partway, the original mesh must still be
// importable as a fallback.
function scaleMeshToTargetSize(meshPath: string, targetSizeCm: number): Promise<string | null> {
  return new Promise((resolve) => {
    const scaledPath = meshPath.replace(/\.obj$/i, "_scaled.obj");
    const child = spawn(IMAGE_PYTHON, [path.join(IMAGE23D_DIR, "scale_mesh.py"), meshPath, String(targetSizeCm), scaledPath]);
    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      console.error("Failed to launch mesh scaling step:", err.message);
      resolve(null);
    });
    child.on("exit", (code) => {
      if (code !== 0 || !fs.existsSync(scaledPath)) {
        console.error("Mesh scaling step failed:", stderr.trim().slice(-1000));
        resolve(null);
        return;
      }
      resolve(scaledPath);
    });
  });
}

// Converts the final (post-scaling, if any) mesh to .glb purely for the
// browser "view model" panel — Fusion needs the .obj, <model-viewer> needs
// glTF, so this runs as an extra step alongside the Fusion import rather
// than replacing it. Best-effort: a failure here shouldn't sink the whole
// reply just because the preview couldn't be generated.
function convertMeshToGlb(meshPath: string, outputPath: string): Promise<boolean> {
  // MODELS_DIR otherwise only gets created inside saveModelsIndex(), which
  // doesn't run until AFTER this succeeds — confirmed directly: the very
  // first conversion failed because its own output directory didn't exist
  // yet. Same class of bug as saveHistory()/writeFile() earlier.
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  return new Promise((resolve) => {
    const child = spawn(IMAGE_PYTHON, [path.join(IMAGE23D_DIR, "convert_to_glb.py"), meshPath, outputPath]);
    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      console.error("Failed to launch GLB conversion step:", err.message);
      resolve(false);
    });
    child.on("exit", (code) => {
      if (code !== 0 || !fs.existsSync(outputPath)) {
        console.error("GLB conversion step failed:", stderr.trim().slice(-1000));
        resolve(false);
        return;
      }
      resolve(true);
    });
  });
}

// Runs a single-mesh edit operation (scale-factor/mirror/simplify) via
// edit_mesh.py. Writes to a separate output file — never overwrites the
// input — same reasoning as scaleMeshToTargetSize/repairMesh: a failed
// edit must leave the original mesh intact.
function editMesh(
  meshPath: string,
  outputPath: string,
  operation: "scale-factor" | "mirror" | "simplify" | "simplify-percent",
  param?: string
): Promise<boolean> {
  return new Promise((resolve) => {
    const args = [path.join(IMAGE23D_DIR, "edit_mesh.py"), meshPath, outputPath, operation];
    if (param !== undefined) args.push(param);
    const child = spawn(IMAGE_PYTHON, args);
    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      console.error("Failed to launch mesh edit step:", err.message);
      resolve(false);
    });
    child.on("exit", (code) => {
      if (code !== 0 || !fs.existsSync(outputPath)) {
        console.error("Mesh edit step failed:", stderr.trim().slice(-1000));
        resolve(false);
        return;
      }
      resolve(true);
    });
  });
}

interface MeshRepairReport {
  watertightBefore: boolean;
  watertightAfter: boolean;
  componentsFound: number;
  componentDroppedCount: number;
  repaired: boolean;
  remeshed: boolean;
  usable: boolean;
  reason: string | null;
}

// Validates the raw generation output before it's trusted for Fusion import
// or slicing — Hunyuan3D-2 occasionally produces a "detached limb" mesh
// (an unrelated stray blob disconnected from the main shape), which passes
// a naive watertight check per-component but is still garbage. Returns
// null if the repair step itself couldn't run (script crash) — that's
// "couldn't validate", not "confirmed broken", so callers should treat it
// as a soft failure and fall back to the unrepaired mesh rather than
// blocking the whole pipeline on a tooling bug. report.usable === false is
// the actual "this mesh is too broken" verdict.
//
// forceRemesh triggers the voxel-remesh fallback (see repair_mesh.py) —
// off by default since it visibly reduces detail (confirmed live) and most
// meshes slice fine without it. Only pass true after a first slice attempt
// on the un-remeshed output has already failed; see sliceModelWithRepairFallback.
function repairMesh(meshPath: string, forceRemesh: boolean = false): Promise<{ outputPath: string; report: MeshRepairReport } | null> {
  jobStep("cleaning up the mesh");
  return new Promise((resolve) => {
    const repairedPath = meshPath.replace(/\.obj$/i, forceRemesh ? "_repaired_remeshed.obj" : "_repaired.obj");
    const args = [path.join(IMAGE23D_DIR, "repair_mesh.py"), meshPath, repairedPath];
    if (forceRemesh) args.push("remesh");
    const child = spawn(IMAGE_PYTHON, args);
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => { stdout += d.toString(); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      console.error("Failed to launch mesh repair step:", err.message);
      resolve(null);
    });
    child.on("exit", (code) => {
      if (code !== 0) {
        console.error("Mesh repair step failed:", stderr.trim().slice(-1000));
        resolve(null);
        return;
      }
      let parsed: any;
      try {
        parsed = JSON.parse(stdout.trim().split("\n").pop() || "");
      } catch {
        console.error("Mesh repair step produced unparseable output:", stdout.trim().slice(-1000));
        resolve(null);
        return;
      }
      const report: MeshRepairReport = {
        watertightBefore: parsed.watertight_before,
        watertightAfter: parsed.watertight_after,
        componentsFound: parsed.components_found,
        componentDroppedCount: parsed.component_dropped_count,
        repaired: parsed.repaired,
        remeshed: Boolean(parsed.remeshed),
        usable: parsed.usable,
        reason: parsed.reason ?? null,
      };
      if (report.usable && !fs.existsSync(repairedPath)) {
        console.error("Mesh repair step reported usable but output file is missing:", repairedPath);
        resolve(null);
        return;
      }
      resolve({ outputPath: report.usable ? repairedPath : "", report });
    });
  });
}

interface SliceResult {
  success: boolean;
  gcodePath?: string;
  estimatedTimeMin?: number;
  estimatedFilamentG?: number;
  error?: string;
  knownCliBug?: boolean;
  doesNotFit?: boolean; // the slicer found nothing fully on the plate
}

// Extracts the header of Metadata/plate_1.gcode from inside the sliced
// .gcode.3mf (itself a zip archive) via Windows' built-in tar, which can
// read zip entries directly — avoids adding a zip-parsing dependency for
// two lines of text. Reads by streaming and stopping early rather than
// buffering the whole file: a real print's gcode body can be many MB, but
// the header lines this needs appear in the first ~20 lines. Confirmed
// live against a real Bambu Studio CLI output: the header contains exactly
// `; total estimated time: <Xh Ym Zs>` and
// `; total filament weight [g] : <N>`.
// Uses an absolute path to Windows' native tar.exe rather than relying on
// PATH — confirmed live that Git for Windows' bundled tar (usually earlier
// on PATH than System32) fails on Windows-style paths with a "cannot
// connect to C: resolve failed" error, since it parses "C:" as a remote
// host spec the way Unix tar does. System32's real tar.exe doesn't have
// that problem.
const WINDOWS_TAR_EXE = "C:/Windows/System32/tar.exe";

// The sliced header's weight is 0.00 g when the filament profile has no density
// (the one in use doesn't), so fall back to working it out from the filament
// length: 1.75 mm PLA at 1.24 g/cm³. A rough figure, which the reply says ("roughly").
const PLA_GRAMS_PER_MM_OF_FILAMENT = (Math.PI * 0.875 * 0.875 * 1.24) / 1000;

function parseSliceEstimate(gcode3mfPath: string): Promise<{ estimatedTimeMin: number | null; estimatedFilamentG: number | null }> {
  return new Promise((resolve) => {
    const child = spawn(WINDOWS_TAR_EXE, ["-xf", gcode3mfPath, "-O", "Metadata/plate_1.gcode"]);
    let buffer = "";
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      child.kill();

      const timeMatch = buffer.match(/total estimated time:\s*([\dhms\s]+?)(?:\r?\n|$)/i);
      let estimatedTimeMin: number | null = null;
      if (timeMatch) {
        const h = timeMatch[1].match(/(\d+)h/);
        const m = timeMatch[1].match(/(\d+)m/);
        const s = timeMatch[1].match(/(\d+)s/);
        if (h || m || s) {
          const totalSeconds = (h ? parseInt(h[1]) * 3600 : 0) + (m ? parseInt(m[1]) * 60 : 0) + (s ? parseInt(s[1]) : 0);
          estimatedTimeMin = Math.round(totalSeconds / 60);
        }
      }
      const weightMatch = buffer.match(/total filament weight \[g\]\s*:\s*([\d.]+)/i);
      const lengthMatch = buffer.match(/total filament length \[mm\]\s*:\s*([\d.]+)/i);
      let estimatedFilamentG = weightMatch ? parseFloat(weightMatch[1]) : null;
      if (!estimatedFilamentG && lengthMatch) {
        estimatedFilamentG = Math.round(parseFloat(lengthMatch[1]) * PLA_GRAMS_PER_MM_OF_FILAMENT * 10) / 10;
      }

      resolve({ estimatedTimeMin, estimatedFilamentG });
    };
    // tar's own exit code isn't reliable here (confirmed live: it can exit
    // non-zero via -O single-entry extraction while still having written
    // valid data to stdout) — success is judged by whether the expected
    // fields were actually found in what was read, not the exit code.
    child.stdout.on("data", (d) => {
      buffer += d.toString();
      if (buffer.length > 4000) finish();
    });
    child.on("error", () => resolve({ estimatedTimeMin: null, estimatedFilamentG: null }));
    child.on("close", finish);
    setTimeout(finish, 5000);
  });
}

// Slices a mesh via Bambu Studio's own CLI (not OrcaSlicer, not GUI
// automation — see PRINTER_SETUP.md for why). Confirmed live: the CLI
// accepts a raw .obj directly (no .3mf wrapper needed), and this exact
// profile/argument combination does not trigger the known P2S
// "nozzle_volume_type" CLI bug — that check below still guards against it
// for other profile combinations that might.
function sliceModel(meshPath: string): Promise<SliceResult> {
  jobStep("slicing it for the printer");
  return new Promise((resolve) => {
    if (!fs.existsSync(BAMBU_STUDIO_EXE)) {
      resolve({ success: false, error: `Bambu Studio not found at ${BAMBU_STUDIO_EXE}. Set BAMBU_STUDIO_EXE in .env, or see PRINTER_SETUP.md.` });
      return;
    }
    if (!BAMBU_MACHINE_PROFILE || !BAMBU_PROCESS_PROFILE || !BAMBU_FILAMENT_PROFILE) {
      resolve({ success: false, error: "Bambu Studio profile paths aren't configured — set BAMBU_MACHINE_PROFILE/BAMBU_PROCESS_PROFILE/BAMBU_FILAMENT_PROFILE in .env (see PRINTER_SETUP.md)." });
      return;
    }

    const gcodePath = meshPath.replace(/\.(obj|3mf)$/i, ".gcode.3mf");
    const args = [
      "--slice", "0",
      "--load-settings", `${BAMBU_MACHINE_PROFILE};${BAMBU_PROCESS_PROFILE}`,
      "--load-filaments", BAMBU_FILAMENT_PROFILE,
      "--export-3mf", gcodePath,
      meshPath,
    ];

    // Confirmed live: the CLI writes a result.json (slice stats) into its
    // own working directory as a side effect of --export-3mf — without an
    // explicit cwd it landed in the repo root. Pointing it at the same
    // directory as the output file keeps it alongside the other
    // already-gitignored generation artifacts instead.
    const startedAt = Date.now();
    const child = spawn(BAMBU_STUDIO_EXE, args, { cwd: path.dirname(gcodePath) });
    let stderr = "";
    let stdout = "";
    child.stdout.on("data", (d) => { stdout += d.toString(); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      resolve({ success: false, error: `Failed to launch Bambu Studio CLI: ${err.message}` });
    });
    child.on("exit", async (code) => {
      if (code !== 0 || !fs.existsSync(gcodePath)) {
        const combined = (stderr + stdout).slice(-2000);
        // A reported open GitHub issue on P2S CLI slicing specifically —
        // distinguish it from a generic failure so the reply is actionable
        // instead of an opaque "slicing failed."
        const knownCliBug = /nozzle_volume_type/i.test(combined);
        // The CLI leaves its real reason in result.json, not on stdout/stderr.
        let reason = "";
        let doesNotFit = false;
        try {
          const resultFile = path.join(path.dirname(gcodePath), "result.json");
          if (fs.statSync(resultFile).mtimeMs >= startedAt - 1000) {
            const r = JSON.parse(fs.readFileSync(resultFile, "utf8"));
            reason = r.error_string ?? "";
            doesNotFit = r.return_code === -50 || /no object fully inside/i.test(reason);
          }
        } catch { /* no result.json — fall back to whatever was printed */ }
        resolve({
          success: false,
          doesNotFit,
          error: reason && !combined.trim() ? `Slicing failed: ${reason}` : knownCliBug
            ? 'Bambu Studio\'s CLI slicer hit a known bug on this printer profile ("nozzle_volume_type" error) — see PRINTER_SETUP.md\'s Known Limitations. Slice this one manually in Bambu Studio instead.'
            : `Slicing failed: ${combined || "no output captured"}`,
          knownCliBug,
        });
        return;
      }
      const estimate = await parseSliceEstimate(gcodePath);
      resolve({
        success: true,
        gcodePath,
        ...(estimate.estimatedTimeMin !== null ? { estimatedTimeMin: estimate.estimatedTimeMin } : {}),
        ...(estimate.estimatedFilamentG !== null ? { estimatedFilamentG: estimate.estimatedFilamentG } : {}),
      });
    });
  });
}

interface GeneratedModelEntry {
  id: string;
  subject: string;
  filename: string;
  createdAt: string;
  saved: boolean;
  // Models the user brought in, and edited copies of them (see "Models the user
  // brings in" below). Their real mesh is uploaded-models/<id>/work.ply.
  editable?: boolean;
  editMode?: "inplace" | "copy"; // the answer to "edit this one or make a copy?", once given
  canUndo?: boolean;
  info?: MeshInfo;
  // What the model is, in a few words ("a ring"), from the vision model looking at a picture of it.
  // Worked out once, the first time the user calls the model by what it is instead of "it".
  looksLike?: string;
}

function loadModelsIndex(): GeneratedModelEntry[] {
  try {
    return JSON.parse(fs.readFileSync(MODELS_INDEX_FILE, "utf8"));
  } catch {
    return [];
  }
}

function saveModelsIndex(entries: GeneratedModelEntry[]): void {
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  fs.writeFileSync(MODELS_INDEX_FILE, JSON.stringify(entries, null, 2));
}

// Turns a subject like "rubber duck" into "rubber-duck" for use in a
// filename — used when a model gets saved (see the /save endpoint), not at
// generation time, since the raw timestamp filename is fine until a human
// might actually go looking for the file directly.
function slugify(text: string): string {
  const slug = text.toLowerCase().trim().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return slug || "model";
}

// Registers a freshly-converted .glb, then prunes the oldest UNSAVED
// entries beyond MAX_UNSAVED_MODELS so preview files don't accumulate
// forever with regular use — saved models are exempt from this entirely.
function registerGeneratedModel(subject: string, filename: string): GeneratedModelEntry {
  const entries = loadModelsIndex();
  const entry: GeneratedModelEntry = {
    id: randomUUID(),
    subject,
    filename,
    createdAt: new Date().toISOString(),
    saved: false
  };
  entries.push(entry);

  const unsaved = entries.filter(e => !e.saved);
  if (unsaved.length > MAX_UNSAVED_MODELS) {
    const toPrune = unsaved
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt))
      .slice(0, unsaved.length - MAX_UNSAVED_MODELS);
    const pruneIds = new Set(toPrune.map(e => e.id));
    for (const old of toPrune) {
      removeViewerFile(old.filename);
    }
    saveModelsIndex(entries.filter(e => !pruneIds.has(e.id)));
  } else {
    saveModelsIndex(entries);
  }

  return entry;
}

interface GeneratedImageEntry {
  id: string;
  subject: string;
  filename: string;
  createdAt: string;
  saved: boolean;
}

function loadImagesIndex(): GeneratedImageEntry[] {
  try {
    return JSON.parse(fs.readFileSync(IMAGES_INDEX_FILE, "utf8"));
  } catch {
    return [];
  }
}

function saveImagesIndex(entries: GeneratedImageEntry[]): void {
  fs.mkdirSync(IMAGES_DIR, { recursive: true });
  fs.writeFileSync(IMAGES_INDEX_FILE, JSON.stringify(entries, null, 2));
}

// Same pruning shape as registerGeneratedModel — oldest UNSAVED entries
// beyond MAX_UNSAVED_IMAGES get deleted; saved images are exempt.
function registerGeneratedImage(subject: string, filename: string): GeneratedImageEntry {
  const entries = loadImagesIndex();
  const entry: GeneratedImageEntry = {
    id: randomUUID(),
    subject,
    filename,
    createdAt: new Date().toISOString(),
    saved: false
  };
  entries.push(entry);

  const unsaved = entries.filter(e => !e.saved);
  if (unsaved.length > MAX_UNSAVED_IMAGES) {
    const toPrune = unsaved
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt))
      .slice(0, unsaved.length - MAX_UNSAVED_IMAGES);
    const pruneIds = new Set(toPrune.map(e => e.id));
    for (const old of toPrune) {
      fs.rm(path.join(IMAGES_DIR, old.filename), { force: true }, () => {});
    }
    saveImagesIndex(entries.filter(e => !pruneIds.has(e.id)));
  } else {
    saveImagesIndex(entries);
  }

  return entry;
}

// --- Camera snapshots ---
// Taken only when asked, and only while the camera is switched on in
// Settings. They go in the generated-image registry so the chat shows them
// with SAVE/DISCARD and Telegram sends them back as a photo, but an unsaved
// one is deleted after an hour instead of riding the MAX_UNSAVED_IMAGES
// rotation — pictures of the room shouldn't pile up on disk.
const CAMERA_SNAPSHOT_PREFIX = "camera-";
const CAMERA_SNAPSHOT_KEEP_MS = 60 * 60 * 1000;

function pruneCameraSnapshots(): void {
  const entries = loadImagesIndex();
  const cutoff = Date.now() - CAMERA_SNAPSHOT_KEEP_MS;
  const stale = entries.filter(e => !e.saved && e.filename.startsWith(CAMERA_SNAPSHOT_PREFIX) && Date.parse(e.createdAt) < cutoff);
  if (stale.length === 0) return;
  for (const e of stale) fs.rm(path.join(IMAGES_DIR, e.filename), { force: true }, () => {});
  const staleIds = new Set(stale.map(e => e.id));
  saveImagesIndex(entries.filter(e => !staleIds.has(e.id)));
}
pruneCameraSnapshots();
setInterval(pruneCameraSnapshots, 10 * 60 * 1000).unref();

type CameraShot =
  | { ok: true; entry: GeneratedImageEntry; base64: string; identity: string | null }
  | { ok: false; reply: string };

async function takeCameraSnapshot(): Promise<CameraShot> {
  if (!isVisionEnabled()) {
    return { ok: false, reply: "The camera's switched off at the moment. Turn it on in Settings, or ask me to, and I'll take a look." };
  }
  let res: Awaited<ReturnType<typeof fetch>>;
  try {
    res = await fetch(`${VISION_SERVICE_URL}/snapshot`, { signal: AbortSignal.timeout(20000) });
  } catch {
    return { ok: false, reply: "I can't reach my camera service right now, so I can't take a picture." };
  }
  if (res.status === 409) return { ok: false, reply: "The camera's busy with a face scan. Ask me again once that's finished." };
  if (!res.ok) return { ok: false, reply: "I couldn't get a picture from the camera. Another app might be using it." };

  const buffer = Buffer.from(await res.arrayBuffer());
  pruneCameraSnapshots();
  const filename = `${CAMERA_SNAPSHOT_PREFIX}${Date.now()}.jpg`;
  fs.mkdirSync(IMAGES_DIR, { recursive: true });
  fs.writeFileSync(path.join(IMAGES_DIR, filename), buffer);
  const stamp = new Date().toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const entry = registerGeneratedImage(`camera snapshot ${stamp}`, filename);

  let identity: string | null = null;
  try {
    const status = await visionFetch("/status", undefined, 1500);
    if (status.ok) identity = status.data?.identity ?? null;
  } catch {
    // just no name to mention
  }
  return { ok: true, entry, base64: buffer.toString("base64"), identity };
}

// "One look first": a quick look at a picture before a job that takes minutes. Returns null when the look
// itself fails or isn't in the expected form, so a hiccup here never stops the job the user asked for.
async function firstLook(base64: string): Promise<FirstLook | null> {
  try {
    const raw = await withPurpose("taking one look first", () => callOllamaModel(firstLookPrompt(), 120, CODE_MODEL, 90000, 0, [base64]));
    const look = parseFirstLook(raw);
    console.log(`[look] ${look ? (look.usable ? `looks like "${look.what}" (${look.detail})` : `nothing usable: ${look.reason}`) : `unclear answer ${JSON.stringify(raw.trim().slice(0, 80))}, carrying on`}`);
    return look;
  } catch (err: any) {
    console.warn(`[look] first look failed, carrying on: ${err?.message ?? err}`);
    return null;
  }
}

// Said out loud on the PC before a picture is taken for Telegram, so anyone
// in the room knows the camera is being used from somewhere else. Falls
// back to a Windows chime when the speech service can't talk (e.g. it's
// stopped during a GPU-heavy job).
async function announceOnPc(text: string): Promise<void> {
  const play = (script: string) => new Promise<void>(resolve => {
    execFile("powershell", ["-NoProfile", "-NonInteractive", "-Command", script], { timeout: 20000, windowsHide: true }, () => resolve());
  });
  try {
    const speech = await fetch(`${SPEECH_SERVICE_URL}/speak`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        ...(noahSettings.voice ? { voice: noahSettings.voice } : {}),
        ...(typeof noahSettings.speed === "number" ? { speed: noahSettings.speed } : {})
      }),
      signal: AbortSignal.timeout(15000)
    });
    if (!speech.ok) throw new Error(`speech service returned ${speech.status}`);
    const file = path.join(os.tmpdir(), `noah-announce-${Date.now()}.wav`);
    fs.writeFileSync(file, Buffer.from(await speech.arrayBuffer()));
    await play(`(New-Object Media.SoundPlayer '${file.replace(/'/g, "''")}').PlaySync()`);
    fs.rm(file, { force: true }, () => {});
  } catch (err: any) {
    console.log(`[camera] Spoken announcement failed (${err.message}) — playing a chime instead`);
    await play("[System.Media.SystemSounds]::Exclamation.Play(); Start-Sleep -Milliseconds 800");
  }
}

// Resolves "the model"/"it" in a mesh-edit request to a real registry
// entry. Prefers whichever model the frontend says is currently open in
// the preview panel (openModelId) — the most reliable signal, since it's
// exactly what the user is looking at — and falls back to the most
// recently created entry when nothing is open (e.g. the user says "make
// it bigger" right after a generation, before ever opening the panel).
function resolveEditTargetModel(openModelId?: string | null): GeneratedModelEntry | null {
  const entries = loadModelsIndex();
  if (openModelId) {
    const explicit = entries.find(e => e.id === openModelId);
    if (explicit) return explicit;
  }
  if (entries.length === 0) return null;
  return entries.reduce((newest, e) => (e.createdAt > newest.createdAt ? e : newest));
}

// Swaps a registry entry's file after a successful edit — same id, new
// filename — so SAVE/DISCARD and the viewer panel's "always refetch by
// id" pattern (openModelViewerPanelById) keep working with zero frontend
// changes. Deletes the pre-edit file only after the new one is confirmed
// on disk. saved/id/subject are left untouched, so an already-saved model
// stays saved through an edit.
function replaceGeneratedModelFile(id: string, newAbsolutePath: string): GeneratedModelEntry | null {
  const entries = loadModelsIndex();
  const entry = entries.find(e => e.id === id);
  if (!entry) return null;
  const oldFilename = entry.filename;
  const newFilename = `${Date.now()}.glb`;
  fs.renameSync(newAbsolutePath, path.join(MODELS_DIR, newFilename));
  entry.filename = newFilename;
  saveModelsIndex(entries);
  removeViewerFile(oldFilename);
  return entry;
}

// ---------- Models the user brings in ----------
// A model dropped into Noah is kept as a "work mesh" (uploaded-models/<id>/work.ply,
// millimetres, Z up) and edited there; the .glb in generated-models is only the
// viewer's copy of it. Noah keeps his own copy of the file, so the original in
// Downloads is never touched. Editing, repairing and cutting live in
// image23d/model_tool.py; wording rules in modelEdit.ts.

const UPLOADED_MODELS_DIR = path.join(__dirname, "uploaded-models");
const workFolder = (id: string) => path.join(UPLOADED_MODELS_DIR, id);
const workMesh = (id: string) => path.join(workFolder(id), "work.ply");
const previousMesh = (id: string) => path.join(workFolder(id), "previous.ply");

const modelTool = (args: string[]) => runModelTool(IMAGE_PYTHON, IMAGE23D_DIR, args);

function modelToolProblem(): string | null {
  return fs.existsSync(IMAGE_PYTHON)
    ? null
    : "Editing models needs the pictures and 3D setup, which isn't installed yet (see IMAGE_SETUP.md).";
}

// Beside each viewer file sits the list of parts the page lets you point at (see image23d/mesh_parts.py).
const partsFileFor = (viewerFile: string) => path.join(MODELS_DIR, `${viewerFile}.parts.json`);
function removeViewerFile(viewerFile: string, done: (err: NodeJS.ErrnoException | null) => void = () => {}) {
  fs.rm(partsFileFor(viewerFile), { force: true }, () => {});
  fs.rm(path.join(MODELS_DIR, viewerFile), { force: true }, done);
}

// What the user has picked in the viewer, in words, numbered as the viewer numbers them:
// "1: round hole, 19.9 mm across, 8.3 mm long; 2: flat top, 30 × 30 mm".
function selectionLabel(entry: GeneratedModelEntry, sel?: ModelSelection): string | null {
  if (!sel || sel.modelId !== entry.id || sel.items.length === 0) return null;
  try {
    const list = JSON.parse(fs.readFileSync(partsFileFor(entry.filename), "utf8"));
    const words = sel.items.map(it => (it.scope === "piece" ? list.pieces : list.parts).find((p: any) => p.id === it.id)?.label ?? "a part");
    return words.length === 1 ? words[0] : words.map((w: string, i: number) => `${i + 1}: ${w}`).join("; ");
  } catch {
    return null;
  }
}

function readSelection(raw: any): ModelSelection | undefined {
  if (!raw || typeof raw.modelId !== "string" || !Array.isArray(raw.items)) return undefined;
  const items = raw.items.slice(0, 40)
    .filter((it: any) => it && (it.scope === "part" || it.scope === "piece") && Number.isInteger(it.id) && it.id >= 0)
    .map((it: any) => ({ scope: it.scope, id: it.id }));
  return items.length ? { modelId: raw.modelId, items } : undefined;
}

const newViewerName = () => `${Date.now()}-${randomBytes(3).toString("hex")}.glb`;
const toolArgs = (params: Record<string, string | number>) => Object.entries(params).map(([k, v]) => `${k}=${v}`);
const viewerUrl = (entry: GeneratedModelEntry) => `/generated-models/${entry.filename}`;

// The open model, if it's one the user brought in (the only kind edited this way).
function openEditableModel(id?: string | null): GeneratedModelEntry | null {
  if (!id) return null;
  const entry = loadModelsIndex().find(e => e.id === id);
  return entry && entry.editable && fs.existsSync(workMesh(entry.id)) ? entry : null;
}

function updateModelEntry(id: string, change: (e: GeneratedModelEntry) => void): GeneratedModelEntry | null {
  const entries = loadModelsIndex();
  const entry = entries.find(e => e.id === id);
  if (!entry) return null;
  change(entry);
  saveModelsIndex(entries);
  return entry;
}

type ModelEditResult = { ok: true; entry: GeneratedModelEntry; text: string } | { ok: false; text: string };

// Runs the edits one after another on scratch files and only then commits, so a
// step that fails leaves the model exactly as it was. "inplace" replaces the
// model's mesh (keeping one step to undo); "copy" leaves it alone and saves the
// result as a new model.
async function editModel(entry: GeneratedModelEntry, ops: ToolOp[], mode: "inplace" | "copy"): Promise<ModelEditResult> {
  const scratch = path.join(workFolder(entry.id), "scratch");
  try {
    fs.rmSync(scratch, { recursive: true, force: true });
    fs.mkdirSync(scratch, { recursive: true });
    const view = path.join(scratch, "view.glb");
    const notes: string[] = [];
    let input = workMesh(entry.id);
    let info: MeshInfo | undefined;

    for (let i = 0; i < ops.length; i++) {
      const out = path.join(scratch, `step${i}.ply`);
      const r = await modelTool(["op", input, out, view, ops[i].name, ...toolArgs(ops[i].params)]);
      if (!r.ok || !r.info) {
        const which = ops.length > 1 ? ` (step ${i + 1} of ${ops.length})` : "";
        return { ok: false, text: `I couldn't do that${which}: ${(r.error ?? "the mesh tool failed").replace(/\.$/, "")}. Nothing was changed.` };
      }
      notes.push(r.note ?? ops[i].say);
      info = r.info;
      input = out;
    }

    const viewerName = newViewerName();
    fs.mkdirSync(MODELS_DIR, { recursive: true });
    fs.copyFileSync(view, path.join(MODELS_DIR, viewerName));
    if (fs.existsSync(`${view}.parts.json`)) fs.copyFileSync(`${view}.parts.json`, partsFileFor(viewerName));

    const entries = loadModelsIndex();
    const stored = entries.find(e => e.id === entry.id);
    if (!stored) return { ok: false, text: "That model has been discarded, so there's nothing to edit." };

    let result: GeneratedModelEntry;
    if (mode === "inplace") {
      fs.copyFileSync(workMesh(entry.id), previousMesh(entry.id));
      fs.copyFileSync(input, workMesh(entry.id));
      dropPendingPrintFor(entry.id);
      removeViewerFile(stored.filename);
      stored.filename = viewerName;
      stored.canUndo = true;
      stored.info = info;
      result = stored;
    } else {
      const id = randomUUID();
      fs.mkdirSync(workFolder(id), { recursive: true });
      fs.copyFileSync(input, workMesh(id));
      let copyName = nextCopyName(stored.subject);
      while (entries.some(e => e.subject === copyName)) copyName = nextCopyName(copyName);
      result = {
        id, subject: copyName, filename: viewerName, createdAt: new Date().toISOString(),
        saved: true, editable: true, editMode: "inplace", canUndo: false, info,
      };
      entries.push(result);
    }
    saveModelsIndex(entries);

    let text = `Done: ${notes.join("; ")}. It's now ${sizeText(info!)}.`;
    text += mode === "inplace"
      ? ` Say "undo" to put it back.`
      : ` Saved as "${result.subject}", and "${stored.subject}" is untouched. I'll keep editing this copy.`;
    return { ok: true, entry: result, text };
  } catch (err: any) {
    console.error("Model edit failed:", err);
    return { ok: false, text: `I couldn't do that: ${err.message}. Nothing was changed.` };
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true });
  }
}

// Puts back the mesh from before the last in-place edit.
async function undoModelEdit(entry: GeneratedModelEntry): Promise<boolean> {
  if (!entry.canUndo || !fs.existsSync(previousMesh(entry.id))) return false;
  const viewerName = newViewerName();
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  const view = await modelTool(["view", previousMesh(entry.id), path.join(MODELS_DIR, viewerName)]);
  const inspected = view.ok ? await modelTool(["inspect", previousMesh(entry.id)]) : view;
  if (!view.ok) return false;
  fs.copyFileSync(previousMesh(entry.id), workMesh(entry.id));
  fs.rmSync(previousMesh(entry.id), { force: true });
  dropPendingPrintFor(entry.id);
  const oldView = entry.filename;
  updateModelEntry(entry.id, e => { e.filename = viewerName; e.canUndo = false; if (inspected.info) e.info = inspected.info; });
  removeViewerFile(oldView);
  return true;
}

// Plate size of the configured printer, read from its machine profile and the
// profiles that one inherits from, so a model that can't fit is caught before the
// slicer fails with a vague message. null when the profile can't be read.
function printerPlate(): { x: number; y: number; z: number } | null {
  try {
    let file = BAMBU_MACHINE_PROFILE;
    let area: string[] | null = null;
    let height: number | null = null;
    for (let i = 0; file && i < 6 && fs.existsSync(file); i++) {
      const p = JSON.parse(fs.readFileSync(file, "utf8"));
      if (!area && Array.isArray(p.printable_area)) area = p.printable_area;
      if (height === null && p.printable_height) height = parseFloat(p.printable_height);
      file = p.inherits ? path.join(path.dirname(file), `${p.inherits}.json`) : "";
    }
    if (!area || !height || Number.isNaN(height)) return null;
    const points = area.map(s => s.split("x").map(Number));
    const xs = points.map(p => p[0]);
    const ys = points.map(p => p[1]);
    const plate = { x: Math.max(...xs) - Math.min(...xs), y: Math.max(...ys) - Math.min(...ys), z: height };
    return Object.values(plate).every(v => Number.isFinite(v) && v > 0) ? plate : null;
  } catch {
    return null;
  }
}

const printTimeText = (min: number) => (min >= 60 ? `${Math.floor(min / 60)} h ${min % 60} min` : `${min} min`);

// Throws away a sliced-but-unsent print (its file too) once the model it was cut
// from has changed or gone, so "print" can never send an out-of-date shape.
function dropPendingPrintFor(modelId: string): void {
  if (pendingPrintJob?.modelId !== modelId) return;
  try { fs.unlinkSync(pendingPrintJob.gcodePath); } catch { /* already gone */ }
  pendingPrintJob = null;
}

// "print it" on a model the user brought in: slice a temporary copy with the
// printer's own profile, then wait for an explicit "print", which hands the file
// to Bambu Connect where the user confirms again. The model itself is never
// changed (holes are closed in the temporary copy only).
async function sliceUploadedModel(entry: GeneratedModelEntry): Promise<ModelTurnReply> {
  const info = entry.info ?? (await modelTool(["inspect", workMesh(entry.id)])).info;
  if (!info) return { response: `I couldn't read "${entry.subject}" to slice it.` };
  const [w, d, h] = info.extents;

  const plate = printerPlate();
  if (plate && (w > plate.x || d > plate.y || h > plate.z)) {
    const room = Math.min(plate.x / w, plate.y / d, plate.z / h);
    const suggestion = Math.floor(Math.max(w, d, h) * room * 0.95);
    return {
      response: `"${entry.subject}" is ${sizeText(info)}, and the printer's plate is ${plate.x} × ${plate.y} × ${plate.z} mm, so it won't fit. Make it smaller (say "make it ${suggestion}mm" to shrink it to fit) and I'll slice it again.`,
    };
  }

  fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
  const stamp = `${slugify(entry.subject)}-${Date.now()}`;
  const temps: string[] = [];
  const temp = (name: string) => { const p = path.join(IMAGE23D_TMP_DIR, `${stamp}${name}`); temps.push(p); return p; };
  try {
    let source = workMesh(entry.id);
    let note = "";
    if (!info.watertight) {
      const fixed = temp("-fixed.ply");
      const r = await modelTool(["op", source, fixed, "-", "repair"]);
      if (r.ok) { source = fixed; note = " I closed some holes in a temporary copy to slice it; your model is unchanged."; }
    }

    const obj = temp(".obj");
    const exported = await modelTool(["export", source, obj]);
    if (!exported.ok) return { response: `I couldn't prepare "${entry.subject}" for slicing: ${exported.error ?? "unknown error"}` };
    let result = await sliceModel(obj);

    // Same last resort as generated models: rebuild it as a solid and try once more.
    if (!result.success && !result.doesNotFit && !result.knownCliBug) {
      const solid = temp("-solid.ply");
      const rebuilt = await modelTool(["op", workMesh(entry.id), solid, "-", "rebuild"]);
      if (rebuilt.ok) {
        const solidObj = temp("-solid.obj");
        if ((await modelTool(["export", solid, solidObj])).ok) {
          result = await sliceModel(solidObj);
          if (result.success) note = " I had to rebuild the shape slightly to get it to slice (in a temporary copy; your model is unchanged).";
        }
      }
    }

    if (result.doesNotFit) {
      return { response: `The slicer says "${entry.subject}" doesn't fit on the plate${plate ? ` (${plate.x} × ${plate.y} × ${plate.z} mm)` : ""}. Make it a bit smaller and I'll try again.` };
    }
    if (!result.success || !result.gcodePath) {
      return { response: `I couldn't slice "${entry.subject}": ${result.error ?? "unknown error"}${info.watertight ? "" : ' Try "rebuild it" to turn it into a clean solid first.'}` };
    }

    if (pendingPrintJob) { try { fs.unlinkSync(pendingPrintJob.gcodePath); } catch { /* already gone */ } }
    pendingPrintJob = {
      gcodePath: result.gcodePath,
      subject: entry.subject,
      estimatedTimeMin: result.estimatedTimeMin ?? null,
      estimatedFilamentG: result.estimatedFilamentG ?? null,
      createdAt: Date.now(),
      modelId: entry.id,
    };
    const estimate = result.estimatedTimeMin
      ? ` It should take about ${printTimeText(result.estimatedTimeMin)}${result.estimatedFilamentG ? ` and use roughly ${result.estimatedFilamentG} g of filament` : ""}.`
      : "";
    return {
      response: `Sliced "${entry.subject}" (${sizeText(info)}) and it's ready to print.${estimate} It prints standing as it sits in the viewer, with no supports; if that's the wrong way up, say "flip it upside down" or "rotate it 90 degrees on x" and ask me to print again.${note} Reply "print" to hand it off to Bambu Connect (you'll confirm there), or ignore this to skip.`,
    };
  } finally {
    for (const t of temps) fs.rm(t, { force: true }, () => {});
  }
}

// What a chat turn about a model hands back to the page.
interface ModelTurnReply {
  response: string;
  modelId?: string;
  modelUrl?: string;
  modelSubject?: string;
  openModel?: boolean;      // the page should show (or refresh) this model in its viewer
  downloadUrl?: string;     // the page should save this file
}

const showModel = (entry: GeneratedModelEntry): Pick<ModelTurnReply, "modelId" | "modelUrl" | "modelSubject" | "openModel"> =>
  ({ modelId: entry.id, modelUrl: viewerUrl(entry), modelSubject: entry.subject, openModel: true });

// Noah asked "edit this one, or make a copy?" and is waiting for the answer.
let pendingMeshEdit: { modelId: string; ops: ToolOp[]; createdAt: number } | null = null;
const PENDING_MESH_EDIT_EXPIRY_MS = 10 * 60 * 1000;
const EDIT_DIRECTLY_ANSWER = /^\s*(?:(?:just\s+)?edit(?:\s+(?:it|this|that|the\s+(?:original|model)))?(?:\s+directly)?|(?:just\s+)?change\s+it(?:\s+directly)?|in\s+place|directly|overwrite(?:\s+it)?|replace\s+it|the\s+original|this\s+one)\s*[.!]?\s*$/i;
const MAKE_COPY_ANSWER = /^\s*(?:(?:make|save)\s+(?:a|an(?:\s+edited)?)\s+copy|copy(?:\s+it)?|a\s+copy|(?:save\s+it\s+)?as\s+a\s+copy|keep\s+(?:the|my)\s+original|(?:a\s+)?new\s+(?:copy|version)|edited\s+copy)\s*[.!]?\s*$/i;
const NEVER_MIND_ANSWER = /^\s*(?:no|cancel|never\s*mind|forget\s+it|skip|stop)\s*[.!]?\s*$/i;

async function runEditTurn(entry: GeneratedModelEntry, ops: ToolOp[], mode: "inplace" | "copy", unclear: string[] = []): Promise<ModelTurnReply> {
  const result = await editModel(entry, ops, mode);
  if (!result.ok) return { response: result.text };
  const missed = unclear.length ? ` I didn't do this part because I didn't understand it: "${unclear.join('", "')}".` : "";
  return { response: result.text + missed, ...showModel(result.entry) };
}

// What to say when someone asks a model they brought in for something the editing
// tools can't do (reshaping it, fitting it to a named object, holes, text...).
// Plain about the limit, and points at what does work, rather than guessing or
// offering to generate a different model.
function cannotEditReply(entry: GeneratedModelEntry, topic: "fit" | "other" = "other"): string {
  const can = 'I can resize it to exact sizes (for example "make it 330mm long" or "make it 10mm taller"), put a round hole in the middle ("put a 10mm hole in the middle"), add a block, cylinder or ball ("add a 20mm cylinder on top"), round the edges ("round the edges by 2mm"), cut off or keep a side, split it in half, flatten the bottom, flip, rotate or mirror it, simplify or repair it, and then print it or send it to Fusion 360.';
  if (topic === "fit") {
    return `I can't work out a fit on my own, because I don't know the size of what "${entry.subject}" has to fit. Tell me the size you need, like "make it 330mm long" or "make the width 140mm", and I'll resize it to match. ${can}`;
  }
  return `I can't do that to "${entry.subject}" yet: I can't reshape a model into something else or add text, slots, chamfers or bevels. ${can}`;
}

// The query and top results out of a "--- WEB SEARCH RESULTS FOR ..." block that was put in the prompt.
function searchQueryUsed(context: string): string {
  return context.match(/--- WEB SEARCH RESULTS FOR "([^"]*)" ---/)?.[1] ?? "that";
}
function searchResultsIn(context: string): { title: string; url: string }[] {
  const body = context.split(/--- WEB SEARCH RESULTS FOR "[^"]*" ---\n/)[1]?.split("\n--- END WEB SEARCH RESULTS ---")[0] ?? "";
  return body.split(/\n\n/).map(block => {
    const lines = block.split("\n");
    return { title: (lines[0] ?? "").replace(/^\d+\.\s*/, ""), url: lines[lines.length - 1] ?? "" };
  }).filter(r => r.title && /^https?:/.test(r.url));
}

// Every reply the claim check changed, kept in a file of its own: noah.log starts again at each launch,
// so without this there is no record of what the model really said.
function recordClaim(kind: ClaimKind, before: string, after: string) {
  try {
    fs.mkdirSync(path.join(__dirname, "logs"), { recursive: true });
    fs.appendFileSync(path.join(__dirname, "logs", "claims.log"), JSON.stringify({ at: new Date().toISOString(), kind, before, after }) + "\n");
  } catch { /* the record is a bonus, never a reason to fail a reply */ }
}

// The one folder the file tools can reach, read from mcp-servers.json, so what Noah says about
// agent mode matches what it can really do. null when no file tools are set up.
function filesystemToolFolder(): string | null {
  if (!hasMcpTools()) return null;
  try {
    const servers = JSON.parse(fs.readFileSync(path.join(__dirname, "mcp-servers.json"), "utf-8")) as { args?: string[] }[];
    const fsServer = servers.find(sv => (sv.args ?? []).some(a => /server-filesystem/.test(a)));
    return fsServer?.args?.[fsServer.args.length - 1] ?? null;
  } catch { return null; }
}

// What the general chat model is told when the user has a model of their own open in the viewer.
// Without it that model guessed: "no 3D model is loaded", or "Want me to do that now?" about an
// edit that only the edit tool can make.
function openModelRule(entry: GeneratedModelEntry | null, picked?: ModelSelection): string {
  if (!entry) return "";
  const pickedLabel = selectionLabel(entry, picked);
  const pick = !pickedLabel ? ""
    : (picked?.items.length ?? 0) > 1
      ? `They have picked ${picked!.items.length} parts of it in the viewer, numbered in the order picked (${pickedLabel}). Changes they ask for apply to the parts they name by number, or to all of them, not the whole model. `
      : `They have clicked one part of it in the viewer: ${pickedLabel}. Changes they ask for apply to that part, not the whole model. `;
  const what = entry.looksLike ? ` (it looks like ${entry.looksLike})` : "";
  const size = entry.info ? `, ${sizeText(entry.info)}` : "";
  return `The user has the 3D model "${entry.subject}"${what}${size} open in the viewer, so one is loaded. ${pick}You cannot change it yourself: a separate tool does that and replies by itself when the user words a change plainly ("make it 10mm taller", "make it 10% bigger", "split it in half", "keep the top half", "put a 10mm hole in the middle", "add a 20mm cylinder on top", "round the edges by 2mm", "repair it") — it did not run for this message. So never say you will resize, cut, scale or edit it, and never ask "want me to do that now?"; if they want a change, tell them to word it like those examples, and don't make up other wordings. It can only resize the whole model, cut, split, flip, rotate, repair, simplify, print or send it to Fusion: not reshape it, change an opening, or add text or colours, or put holes anywhere but the middle, or add anything but a block, cylinder or ball. While they work on it, never end a reply by offering to make a different 3D model or a picture (not even of what you were just talking about) unless they asked for one. \n\n`;
}

// Looks at a picture of the model and says what it is ("a ring"). Remembered on the model, so the
// 9B vision model only loads once per model. Not remembered when it fails, so a later turn can retry.
async function lookAtModel(entry: GeneratedModelEntry): Promise<string> {
  if (entry.looksLike !== undefined) return entry.looksLike;
  fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
  const png = path.join(IMAGE23D_TMP_DIR, `${entry.id}-look.png`);
  try {
    const pic = await modelTool(["picture", workMesh(entry.id), png]);
    if (!pic.ok) { console.warn(`[model] Couldn't draw a picture of "${entry.subject}": ${pic.error ?? "unknown error"}`); return ""; }
    const raw = await callOllamaModel(lookPrompt(entry.subject), 60, CODE_MODEL, 120000, 0, [fs.readFileSync(png).toString("base64")]);
    const look = cleanLook(raw);
    console.log(`[model] Looked at "${entry.subject}": ${look ? `"${look}"` : "nothing usable"} (model said ${JSON.stringify(raw.trim().slice(0, 80))})`);
    updateModelEntry(entry.id, e => { e.looksLike = look; });
    return look;
  } catch (err: any) {
    console.warn("[model] Looking at the model failed:", err.message);
    return "";
  } finally {
    fs.rm(png, { force: true }, () => {});
  }
}

// "make the ring fit a finger" -> "make it fit a finger". The model answers to the words in its own
// name; when those don't cover the noun, it is looked at once (lookAtModel) to see what it is.
async function wordItAsIt(message: string, entry: GeneratedModelEntry): Promise<string | null> {
  let check = swapReferentForIt(message, modelWords(entry.subject, entry.looksLike));
  if (check && "needsLook" in check && entry.looksLike === undefined) {
    const look = await lookAtModel(entry);
    check = look ? swapReferentForIt(message, modelWords(entry.subject, look)) : null;
  }
  return check && "swapped" in check ? check.swapped : null;
}

// Looks up how big something is ("rtx 3060ti x trio"): a web search, the small model
// reads the results, and the answer only counts if its numbers really are in them
// (checkSizeAnswer). null when the search is down or nothing clear turns up.
async function lookUpObjectSize(target: string): Promise<ObjectSize | null> {
  try {
    const results = await webSearch(`${target} dimensions length width height mm`);
    if (results.length === 0) return null;
    const raw = await callOllamaModel(sizePrompt(target, results), 150, CHAT_MODEL, 30000, 0);
    const size = checkSizeAnswer(raw, results);
    console.log(`[model] Size lookup for "${target}": ${size ? `${size.product} ${size.dimsMm.join(" x ")} mm (${size.source})` : "nothing clear found"}`);
    return size;
  } catch (err: any) {
    console.error("Size lookup failed:", err.message);
    return null;
  }
}

// "Make this fit <thing>": find the thing's size and put it next to the model's, then
// ask which side should match. Which way round a part has to go can't be worked out
// from the sizes alone, so the resize itself stays the user's call.
async function fitReply(entry: GeneratedModelEntry, target: string): Promise<string> {
  // A body ("the average man's ring finger"): no stated size to look up, and the fit depends on an
  // opening the tool can't measure or change. Say so, and give what can be done.
  if (isBodyTarget(target)) {
    const finger = /\bfinger\b/i.test(target)
      ? ' For reference, a man\'s ring usually needs an inside diameter of about 19 to 20 mm (roughly US size 9 to 10).'
      : "";
    return `"${entry.subject}" has to fit ${target}, which comes down to the size of its opening, and I can't measure or change that: I can only resize the whole model, which changes the outside too.${finger} If you measure the opening yourself (calipers across the inside), tell me and I'll scale the whole model by the difference: for a 17 mm opening that should be 19.5 mm, that's "make it 15% bigger". I haven't changed anything.`;
  }
  const found = await lookUpObjectSize(target);
  if (!found) {
    return `I looked for the size of "${target}" online but couldn't find it stated clearly. ${cannotEditReply(entry, "fit")}`;
  }
  const given = found.dimsMm.filter(v => v > 0);
  const longest = Math.max(...given);
  const room = Math.ceil(longest + 7);
  const model = entry.info ? sizeText(entry.info) : "an unknown size";
  const from = found.source ? `, going by ${found.source}` : "";
  return `${found.product} is about ${given.join(" × ")} mm (length × width × height)${from}. "${entry.subject}" is ${model}. I can't tell which way round it has to go, so I haven't changed anything: tell me which side should match. For example "make it ${room}mm long" would give its longest side the card's ${longest} mm plus a little room, or "make the width ${room}mm" to set the width instead. I can't check the clearances inside the shape myself, so double-check it against the card.`;
}

// Everything said about a model the user has open in the viewer. Returns null
// when the message isn't about it, so normal chat carries on.
// "Which half should I keep?" was just asked about this model, so "bottom half" is the answer.
let pendingHalfQuestion: { modelId: string; createdAt: number } | null = null;
// A question about a size ("How wide should the hole be?", "What size should the block be?", "How much should the edges be rounded?"): the next message can be just the size.
let pendingHoleQuestion: { modelId: string; createdAt: number; original: string; answer: (text: string, original: string) => string | null } | null = null;

async function handleModelTurn(message: string, openModelId?: string | null, picked?: ModelSelection): Promise<ModelTurnReply | null> {
  let text = message.trim();
  if (pendingMeshEdit && Date.now() - pendingMeshEdit.createdAt > PENDING_MESH_EDIT_EXPIRY_MS) pendingMeshEdit = null;

  if (pendingMeshEdit) {
    const pending = pendingMeshEdit;
    const waiting = loadModelsIndex().find(e => e.id === pending.modelId);
    if (!waiting || !fs.existsSync(workMesh(waiting.id))) {
      pendingMeshEdit = null;
    } else if (NEVER_MIND_ANSWER.test(text)) {
      pendingMeshEdit = null;
      return { response: "Okay, I've left it as it is." };
    } else if (EDIT_DIRECTLY_ANSWER.test(text) || MAKE_COPY_ANSWER.test(text)) {
      pendingMeshEdit = null;
      const mode = EDIT_DIRECTLY_ANSWER.test(text) ? "inplace" : "copy";
      const entry = updateModelEntry(waiting.id, e => { e.editMode = mode; }) ?? waiting;
      return await runEditTurn(entry, pending.ops, mode);
    }
  }

  const entry = openEditableModel(openModelId);
  if (!entry) return null;

  if (pendingHalfQuestion && pendingHalfQuestion.modelId === entry.id && Date.now() - pendingHalfQuestion.createdAt < PENDING_MESH_EDIT_EXPIRY_MS) {
    const asked = answerToWhichHalf(text);
    if (asked) { console.log(`[model] Read "${text}" as the answer to "which half?": "${asked}"`); text = asked; }
  }
  pendingHalfQuestion = null;   // only the very next message answers it
  if (pendingHoleQuestion && pendingHoleQuestion.modelId === entry.id && Date.now() - pendingHoleQuestion.createdAt < PENDING_MESH_EDIT_EXPIRY_MS) {
    const asked = pendingHoleQuestion.answer(text, pendingHoleQuestion.original);
    if (asked) { console.log(`[model] Read "${text}" as the answer to a size question: "${asked}"`); text = asked; }
  }
  pendingHoleQuestion = null;

  // A part picked in the viewer (hover and click) makes "this wall" mean that part.
  const selection = picked && picked.modelId === entry.id ? picked : undefined;
  let pickedNumbers: number[] | null = null;       // which of the picked parts the message names (null: all of them)
  let namedWhich = false;                          // ... and whether it named any (by number or "them")
  if (selection) {
    const w = readPickWording(text, selection.items.length);
    if (w && "problem" in w) return { response: w.problem };
    if (w) {
      console.log(`[model] Read "${text}" as: "${w.text}" (picked parts ${w.numbers ? w.numbers.join(", ") : "all"})`);
      text = w.text; pickedNumbers = w.numbers; namedWhich = true;
    } else {
      const pointed = pointedAtPart(text);
      if (pointed) {
        if (selection.items.length > 1) {
          return { response: `You have ${selection.items.length} parts picked, so I don't know which "${text.match(/\b(?:this|that|the)\s+\w+/i)?.[0] ?? "this"}" is. Say its number, for example "make 2 10mm taller", or "make them all ..." for every picked part.` };
        }
        console.log(`[model] Read "${text}" as: "${pointed}" (a picked part)`); text = pointed;
      }
    }
  } else if (looksLikeEdit(text)) {
    const w = readPickWording(text, 0);
    if (w && "problem" in w && fs.existsSync(partsFileFor(entry.filename))) return { response: w.problem };
  }

  if (/\bask\s+me\s+(?:each|every)\s+time\b|\bask\s+me\s+again\b|\bstop\s+remembering\b/i.test(text)) {
    updateModelEntry(entry.id, e => { delete e.editMode; });
    return { response: `Okay, I'll ask whether to edit "${entry.subject}" directly or make a copy next time.` };
  }

  let command = parseModelCommand(text);
  if (!command) {
    // Not worded as "it"/"this model" — maybe "the ring". If that noun is the model, read it as "it";
    // and if it is the model but the wording still isn't something that can be done, say so honestly
    // instead of letting the general chat model claim no model is open.
    const asIt = await wordItAsIt(text, entry);
    if (!asIt) {
      // "make this wall 10mm tall" with nothing picked: not the whole model, so ask which part.
      if (!selection && pointsAtAPart(text) && fs.existsSync(partsFileFor(entry.filename))) {
        return { response: "Which part do you mean? Hover over the model and click it (it lights up), then say it again. Double-click picks the whole model." };
      }
      return null;
    }
    console.log(`[model] Read "${text}" as: "${asIt}"`);
    command = parseModelCommand(asIt);
    if (!command) return { response: cannotEditReply(entry, "other") };
  }
  if (command.kind === "ask") {
    if (command.question && WHICH_HALF_QUESTION.test(command.question)) pendingHalfQuestion = { modelId: entry.id, createdAt: Date.now() };
    const sizeAnswer = !command.question ? null : HOLE_QUESTION.test(command.question) ? answerToHoleSize : ADD_QUESTION.test(command.question) ? answerToAddSize : ROUND_QUESTION.test(command.question) ? answerToRoundSize : null;
    if (sizeAnswer) pendingHoleQuestion = { modelId: entry.id, createdAt: Date.now(), original: text, answer: sizeAnswer };
    return { response: command.question ?? "Could you say a bit more about what to change?" };
  }
  if (command.kind === "cannot") {
    if (command.topic === "fit" && command.target) return { response: await fitReply(entry, command.target) };
    return { response: cannotEditReply(entry, command.topic) };
  }
  const problem = modelToolProblem();
  if (problem) return { response: problem };

  if (command.kind === "edit" && command.ops.some(o => o.name === "delete-part") && !selection) {
    return { response: "Which part should I remove? Hover over the model and click it first (it lights up), then say \"delete this\". I won't delete the whole model." };
  }
  if (command.kind === "edit" && selection) {
    // Several picks and the message didn't say which ("make it 20mm across"): ask rather than guess.
    if (selection.items.length > 1 && !namedWhich && command.ops.every(o => PART_EDIT_NAMES.has(o.name))) {
      return { response: `You have ${selection.items.length} parts picked. Say which: for example "make 1 and 2 20mm across" or "delete 3", or say "them" for every picked part ("make them 20mm across").` };
    }
    const mapped = opsForSelection(command.ops, selection, pickedNumbers);
    if ("problem" in mapped) return { response: mapped.problem };
    command = { ...command, ops: mapped.ops };
    console.log(`[model] Applying to picked parts: ${selectionLabel(entry, selection) ?? selection.items.length + " picked"}`);
  }

  if (command.kind === "undo") {
    if (!(await undoModelEdit(entry))) return { response: `There's nothing to undo on "${entry.subject}".` };
    const back = loadModelsIndex().find(e => e.id === entry.id)!;
    return { response: `Undone. "${back.subject}" is back to ${back.info ? sizeText(back.info) : "how it was"}.`, ...showModel(back) };
  }

  if (command.kind === "info") {
    const r = await modelTool(["inspect", workMesh(entry.id)]);
    if (!r.ok || !r.info) return { response: `I couldn't read that model: ${r.error ?? "unknown error"}` };
    let hint = "";
    if (!r.info.watertight) hint = ' Say "repair it" to close the holes.';
    else if (r.info.pieces > 1) hint = " It's made of separate pieces, so check that's what you expect.";
    return { response: `"${entry.subject}" is ${describeModel(r.info)}.${hint}` };
  }

  if (command.kind === "download") {
    const format = command.format ?? "stl";
    return { response: `Here's "${entry.subject}" as ${format.toUpperCase()} (in millimetres).`, downloadUrl: `/api/models/${entry.id}/export?format=${format}` };
  }

  if (command.kind === "fusion") {
    fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
    const forFusion = path.join(IMAGE23D_TMP_DIR, `${entry.id}-fusion.stl`);
    // Fusion reads imported meshes as centimetres; the model is in millimetres.
    const exported = await modelTool(["export", workMesh(entry.id), forFusion, "scale=0.1"]);
    if (!exported.ok) return { response: `I couldn't prepare it for Fusion: ${exported.error ?? "unknown error"}` };
    const sent = await importMeshToFusion(forFusion);
    fs.rm(forFusion, { force: true }, () => {});
    return { response: sent.success ? `Sent "${entry.subject}" to Fusion 360.` : `Fusion didn't take it: ${sent.error ?? "unknown error"}` };
  }

  if (command.kind === "print") return await sliceUploadedModel(entry);

  // An edit. Which way: said in the message, else remembered for this model, else ask.
  const mode = command.copy === true ? "copy" : command.copy === false ? "inplace" : entry.editMode;
  if (!mode) {
    pendingMeshEdit = { modelId: entry.id, ops: command.ops, createdAt: Date.now() };
    return {
      response: `Edit "${entry.subject}" directly, or keep it and make an edited copy? Reply "edit it" or "copy". I'll remember what you pick for this model.`,
    };
  }
  return await runEditTurn(entry, command.ops, mode, command.unclear);
}

// SearXNG's image category, used to find a reference photo for a named
// subject before running it through the local image-to-3D model.
async function webImageSearch(query: string): Promise<string[]> {
  try {
    const url = `${SEARXNG_URL}/search?q=${encodeURIComponent(query)}&format=json&categories=images`;
    const res = await fetch(url);

    if (!res.ok) {
      console.error("SearXNG image search failed:", res.status, await res.text().catch(() => ""));
      return [];
    }

    const data = await res.json() as { results?: any[] };
    return (data.results ?? [])
      .map((r: any) => r.img_src as string)
      // SearXNG's image category mixes in unrelated dev-icon SVGs as noise
      // (confirmed directly: devicons/lucide-static entries showing up for
      // completely unrelated queries) — Hunyuan3D and the vision-model
      // verification step both need a real raster photo, and Ollama flatly
      // rejects SVGs ("Failed to load image or audio file"), so there's no
      // point letting them occupy a candidate slot.
      .filter((src: unknown): src is string => typeof src === "string" && /^https?:\/\//.test(src) && !/\.svg(\?|$)/i.test(src));
  } catch (err) {
    console.error("Web image search error (is SearXNG running at " + SEARXNG_URL + "?):", err);
    return [];
  }
}

// Best-effort cleanup for the reference image and intermediate mesh files
// created per image-to-3D request — this path is the only thing writing to
// IMAGE23D_TMP_DIR, and without this it grows unbounded since nothing else
// ever revisits old requests. Swallows errors since a leftover file here is
// harmless and the request has already been answered by the time this runs.
function cleanupTempFiles(paths: (string | null | undefined)[]): void {
  for (const p of paths) {
    if (!p) continue;
    fs.rm(p, { force: true }, (err) => {
      if (err) console.error("Temp file cleanup failed:", p, err.message);
    });
  }
}

// The cleanup above misses what has to outlive its request (a sliced print
// file waiting to be sent) and anything left when a request fails part-way.
// Those are cleared once they're a week old.
const TMP_KEEP_MS = 7 * 24 * 60 * 60 * 1000;

function pruneOldTempFiles(): void {
  let names: string[];
  try {
    names = fs.readdirSync(IMAGE23D_TMP_DIR);
  } catch {
    return; // nothing has been made yet
  }
  let removed = 0;
  for (const name of names) {
    const file = path.join(IMAGE23D_TMP_DIR, name);
    if (pendingPrintJob?.gcodePath === file) continue;
    try {
      const info = fs.statSync(file);
      if (!info.isFile() || Date.now() - info.mtimeMs < TMP_KEEP_MS) continue;
      fs.rmSync(file, { force: true });
      removed++;
    } catch {
      // in use or already gone: the next pass will see
    }
  }
  if (removed) console.log(`[cleanup] removed ${removed} working file(s) more than a week old`);
}
pruneOldTempFiles();
setInterval(pruneOldTempFiles, 24 * 60 * 60 * 1000).unref();

async function downloadImageToFile(imageUrl: string, destPath: string): Promise<boolean> {
  try {
    // Some image hosts reject requests with no browser-like User-Agent
    // (hotlink protection) — SearXNG's image results come from arbitrary
    // sites, so this needs to look like a normal browser fetch.
    const res = await fetch(imageUrl, {
      signal: AbortSignal.timeout(15000),
      headers: { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36" }
    });
    if (!res.ok) {
      console.error("Reference image download failed:", imageUrl, "HTTP", res.status);
      return false;
    }
    // Belt-and-suspenders alongside the .svg filter in webImageSearch — a
    // URL with no telltale extension can still serve SVG, HTML (a soft
    // 404), or another format neither Hunyuan3D nor Ollama's vision model
    // can decode, and that's cheaper to catch here than after a wasted
    // verification round-trip.
    const contentType = res.headers.get("content-type") ?? "";
    if (!contentType.startsWith("image/") || contentType.includes("svg")) {
      console.error("Reference image download rejected:", imageUrl, "content-type", contentType);
      return false;
    }
    const buffer = Buffer.from(await res.arrayBuffer());
    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    fs.writeFileSync(destPath, buffer);
    return true;
  } catch (err) {
    console.error("Reference image download error:", imageUrl, err);
    return false;
  }
}

// Tries each candidate URL in turn until one actually downloads — a single
// dead link (404, hotlink protection, or a domain your DNS resolver blocks —
// confirmed directly: a Pi-hole install killed teahub.io and nothing else
// downstream noticed) shouldn't sink the whole search when SearXNG handed
// back several other usable results (typically hundreds). Capped well below
// that since there's no value in exhausting all of them — 10 rather than 5
// specifically because the multiview path's verify callback checks both
// subject match AND full-body framing (confirmed directly: that two-part
// bar has a real rejection rate, so 5 tries wasn't always enough headroom).
async function downloadFirstAvailableImage(urls: string[], destPath: string, verify?: (path: string) => Promise<boolean>): Promise<string | null> {
  for (const url of urls.slice(0, 10)) {
    if (await downloadImageToFile(url, destPath)) {
      if (!verify || await verify(destPath)) return url;
    }
  }
  return null;
}

// Saves a UI-attached image (sent as base64 to keep the client-side upload
// simple, no multipart parsing needed) to a temp file for the image-to-3D
// model to read.
function saveBase64ImageToFile(base64: string, mimeType: string): string {
  const ext = (mimeType.split("/")[1] ?? "jpg").replace("jpeg", "jpg");
  const filePath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}.${ext}`);
  fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
  fs.writeFileSync(filePath, Buffer.from(base64, "base64"));
  return filePath;
}

interface MeshGenerationResult {
  success: boolean;
  meshPath?: string;
  error?: string;
}

// Real generative model with texture-capable output (though this call only
// uses its shape stage; see HUNYUAN3D_DIR's comment above). The first call
// downloads several GB of weights from Hugging Face, hence the long timeout.
function generateMeshWithHunyuan3D(imagePath: string): Promise<MeshGenerationResult> {
  jobStep("building the 3D shape");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    // Must be .obj (or .stl/.3mf) — Fusion's meshBodies.add() only accepts
    // those three formats and rejects .glb with "Unsupported file format"
    // (confirmed directly). trimesh infers export format from the
    // extension, so this alone is enough to fix it.
    const outputPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_hunyuan.obj`);
    const child = spawn(IMAGE_PYTHON, [SHAPE_SCRIPT, imagePath, outputPath], {
      cwd: HUNYUAN3D_DIR,
      // Hugging Face's newer "Xet" transfer backend has a well-documented
      // stalling bug on large files (confirmed directly — a multi-GB weight
      // file hung indefinitely at 0 bytes). Disabling it falls back to the
      // older, reliable HTTP downloader. Only matters for the first run
      // per model (weights are cached locally after), but costs nothing to
      // always set.
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Hunyuan3D generation timed out after 8 minutes." });
    }, 480000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch Hunyuan3D: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Hunyuan3D exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Hunyuan3D finished but no mesh file was produced." });
        return;
      }
      resolve({ success: true, meshPath: outputPath });
    });
  });
}

interface NovelViewResult {
  success: boolean;
  leftPath?: string;
  backPath?: string;
  error?: string;
}

// Generates the "left" and "back" views for the multiview pipeline from one
// verified seed image, via Zero123++ (see IMAGE_GEN_ROADMAP.md) — replaces
// sourcing all three angles from independent web searches, which could
// (and once confirmed did) disagree on pose/style since they're not from
// one coordinated photoshoot. Consistency is enforced by construction here:
// one model generates all views from one seed in a single pass.
function generateNovelViews(seedImagePath: string, leftPath: string, backPath: string): Promise<NovelViewResult> {
  jobStep("drawing the side and back views");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const child = spawn(IMAGE_PYTHON, [NOVEL_VIEW_SCRIPT, seedImagePath, leftPath, backPath], {
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    // Placeholder pending real first-run timing (weights are smaller than
    // Hunyuan3D-2mv's, but this hasn't been measured against a production
    // machine yet) — same honesty as the 45-minute figure below.
    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Novel-view generation timed out after 20 minutes." });
    }, 1200000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch novel-view generation: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Novel-view generation exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(leftPath) || !fs.existsSync(backPath)) {
        resolve({ success: false, error: "Novel-view generation finished but didn't produce both output images." });
        return;
      }
      resolve({ success: true, leftPath, backPath });
    });
  });
}

interface PoseGuidedSeedResult {
  success: boolean;
  imagePath?: string;
  error?: string;
}

// Replaces an unreliable action-pose search photo with a clean,
// neutral-pose image generated from text + a fixed canonical pose skeleton
// (image23d/assets/canonical_pose.png) — see DYNAMIC_POSE_PATTERN's
// comment below and IMAGE_GEN_ROADMAP.md for why. generateNovelViews above
// faithfully reproduces whatever pose its seed shows, so a bad pose has to
// be fixed before that step runs, not after.
// customSkeletonPath (from extractPoseSkeleton below) swaps in a per-request
// pose instead of the fixed canonical one — see IMAGE_GEN_ROADMAP.md's
// custom-pose-reference section. Omitted, this call is unchanged from
// before that feature existed.
function generatePoseGuidedSeed(prompt: string, outputPath: string, customSkeletonPath?: string | null): Promise<PoseGuidedSeedResult> {
  jobStep("making a clean picture of the pose to work from");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const args = [POSE_SEED_SCRIPT, prompt, outputPath];
    if (customSkeletonPath) args.push(customSkeletonPath);
    const child = spawn(IMAGE_PYTHON, args, {
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    // Placeholder pending real first-run timing on a cold cache — confirmed
    // live at ~16-25s once weights are cached, but first run also pays a
    // multi-GB download (SDXL base + ControlNet-openpose). Same honesty as
    // generateNovelViews' 20-minute placeholder.
    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Pose-guided seed generation timed out after 10 minutes." });
    }, 600000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch pose-guided seed generation: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Pose-guided seed generation exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Pose-guided seed generation finished but didn't produce an output image." });
        return;
      }
      resolve({ success: true, imagePath: outputPath });
    });
  });
}

interface GeneratedImageResult {
  success: boolean;
  imagePath?: string;
  error?: string;
}

// Plain text-to-image generation — same spawn shape as
// generatePoseGuidedSeed above, just no customSkeletonPath/ControlNet.
function generateImage(prompt: string, outputPath: string): Promise<GeneratedImageResult> {
  jobStep("drawing the picture");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const child = spawn(IMAGE_PYTHON, [IMAGE_GEN_SCRIPT, prompt, outputPath], {
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Image generation timed out after 10 minutes." });
    }, 600000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch image generation: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Image generation exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Image generation finished but didn't produce an output image." });
        return;
      }
      resolve({ success: true, imagePath: outputPath });
    });
  });
}

// SDXL img2img restyling — identical shape to generateImage above, just
// spawning edit_image.py with an extra input-image-path argument ahead of
// the prompt. Reuses GeneratedImageResult; no new type needed.
function editImage(inputPath: string, prompt: string, outputPath: string): Promise<GeneratedImageResult> {
  jobStep("restyling the photo");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const child = spawn(IMAGE_PYTHON, [IMAGE_EDIT_SCRIPT, inputPath, prompt, outputPath], {
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Image editing timed out after 10 minutes." });
    }, 600000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch image editing: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Image editing exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Image editing finished but didn't produce an output image." });
        return;
      }
      resolve({ success: true, imagePath: outputPath });
    });
  });
}

interface PoseSkeletonReport {
  usable: boolean;
  reason: string | null;
  maxPairwiseOverlap: number;
}

// Extracts a live pose skeleton from a user-attached reference image (via
// extract_pose_skeleton.py's rtmlib pose estimator), for use as
// generatePoseGuidedSeed's customSkeletonPath instead of the fixed
// canonical pose — see IMAGE_GEN_ROADMAP.md's custom-pose-reference
// section. report.usable === false means the pose looked too
// occluded/overlapping to trust (the same failure mode the fixed
// canonical pose exists to avoid) — callers should fall back to the
// canonical pose, not fail the request. Returns null (not a report) if the
// extraction step itself couldn't run — same soft-failure posture as
// repairMesh: "couldn't check" isn't the same as "confirmed risky".
function extractPoseSkeleton(referenceImagePath: string, outputSkeletonPath: string): Promise<{ skeletonPath: string; report: PoseSkeletonReport } | null> {
  return new Promise((resolve) => {
    const child = spawn(IMAGE_PYTHON, [SKELETON_SCRIPT, referenceImagePath, outputSkeletonPath]);
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => { stdout += d.toString(); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });
    child.on("error", (err) => {
      console.error("Failed to launch pose skeleton extraction:", err.message);
      resolve(null);
    });
    child.on("exit", (code) => {
      if (code !== 0) {
        console.error("Pose skeleton extraction failed:", stderr.trim().slice(-1000));
        resolve(null);
        return;
      }
      let parsed: any;
      try {
        parsed = JSON.parse(stdout.trim().split("\n").pop() || "");
      } catch {
        console.error("Pose skeleton extraction produced unparseable output:", stdout.trim().slice(-1000));
        resolve(null);
        return;
      }
      if (!fs.existsSync(outputSkeletonPath)) {
        console.error("Pose skeleton extraction reported success but wrote no skeleton file:", outputSkeletonPath);
        resolve(null);
        return;
      }
      const report: PoseSkeletonReport = {
        usable: Boolean(parsed.usable),
        reason: parsed.reason ?? null,
        maxPairwiseOverlap: parsed.max_pairwise_overlap ?? 0,
      };
      resolve({ skeletonPath: outputSkeletonPath, report });
    });
  });
}

// Feeds a seed image plus two generated angle views (see
// generateNovelViews above) into Hunyuan3D-2mv. Downloads its own multi-GB
// weights from tencent/Hunyuan3D-2mv on first run, on top of the
// shape-only model's weights.
function generateMeshWithHunyuan3DMultiview(frontPath: string, leftPath: string, backPath: string): Promise<MeshGenerationResult> {
  jobStep("building the 3D shape");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const outputPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_hunyuan_mv.obj`);
    const child = spawn(IMAGE_PYTHON, [MULTIVIEW_SCRIPT, frontPath, leftPath, backPath, outputPath], {
      cwd: HUNYUAN3D_DIR,
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    const timeout = setTimeout(() => {
      child.kill();
      // 45 minutes, not 10 — the first-ever call downloads its own multi-GB
      // weight set from tencent/Hunyuan3D-2mv (confirmed directly: the base
      // Hunyuan3D-2 weights alone took ~30 minutes on this connection), on
      // top of whatever the actual diffusion pass needs afterward.
      resolve({ success: false, error: "Hunyuan3D multiview generation timed out after 45 minutes." });
    }, 2700000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch Hunyuan3D multiview: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Hunyuan3D multiview exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Hunyuan3D multiview finished but no mesh file was produced." });
        return;
      }
      resolve({ success: true, meshPath: outputPath });
    });
  });
}

interface TexturePaintResult {
  success: boolean;
  glbPath?: string;
  error?: string;
}

// Texture+paint stage (Hunyuan3DPaintPipeline) — takes the repaired mesh
// plus one or more reference images and produces a textured .glb directly,
// replacing the plain untextured GLB conversion step in the image-fusion
// branch (see that branch's comment for why this runs post-repair).
// imagePaths should include the left/back novel-view images when
// available, not just the front seed — confirmed directly: the paint
// pipeline accepts a list and genuinely uses it (real back-of-costume
// texture instead of near-blank guesswork), with no front-quality cost.
// enable_model_cpu_offload() is set inside run_texture_paint.py itself,
// not passed as a flag here — confirmed live, peak VRAM is ~7.2GB,
// comfortable on this 16GB card.
function generateTexturedGlb(meshPath: string, imagePaths: string[], outputPath: string): Promise<TexturePaintResult> {
  jobStep("painting the colours on");
  return new Promise((resolve) => {
    if (!fs.existsSync(IMAGE_PYTHON)) {
      resolve({ success: false, error: `Image Python environment not found at ${IMAGE_PYTHON} — see IMAGE_SETUP.md.` });
      return;
    }

    const child = spawn(IMAGE_PYTHON, [TEXTURE_SCRIPT, meshPath, outputPath, ...imagePaths], {
      cwd: HUNYUAN3D_DIR,
      env: { ...process.env, HF_HUB_DISABLE_XET: "1" }
    });

    let stderr = "";
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    // First run also downloads hunyuan3d-paint-v2-0-turbo AND
    // hunyuan3d-delight-v2-0 — confirmed live at ~26 minutes combined on
    // this connection. Generation itself is fast once cached (confirmed
    // live: ~163s), so 40 minutes leaves real margin rather than being a
    // guess.
    const timeout = setTimeout(() => {
      child.kill();
      resolve({ success: false, error: "Texture generation timed out after 40 minutes." });
    }, 2400000);

    child.on("error", (err) => {
      clearTimeout(timeout);
      resolve({ success: false, error: `Failed to launch texture generation: ${err.message}` });
    });

    child.on("exit", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        resolve({ success: false, error: stderr.trim().slice(-2000) || `Texture generation exited with code ${code}` });
        return;
      }
      if (!fs.existsSync(outputPath)) {
        resolve({ success: false, error: "Texture generation finished but no .glb file was produced." });
        return;
      }
      resolve({ success: true, glbPath: outputPath });
    });
  });
}

// Mirrors executeFusionScript's shape, but hits the bridge's mesh-import
// endpoint instead of exec()'ing generated code.
async function importMeshToFusion(meshPath: string): Promise<FusionExecutionResult> {
  jobStep("importing it into Fusion 360");
  try {
    const res = await fetch(`${FUSION_BRIDGE_URL}/import-mesh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: meshPath }),
      signal: AbortSignal.timeout(35000)
    });

    if (!res.ok) {
      return { success: false, error: `Fusion bridge returned HTTP ${res.status}` };
    }

    return await res.json() as FusionExecutionResult;
  } catch (err: any) {
    return {
      success: false,
      error: `Could not reach the Fusion 360 bridge at ${FUSION_BRIDGE_URL}: ${err.message}. ` +
        `Is Fusion 360 running with the NoahFusionBridge add-in active?`
    };
  }
}

// Real system telemetry for the HUD, replacing what used to be Math.random()
// fake fluctuations — COGNITION/DATA GRID/SPEECH reflect whether the backing
// services (Ollama, SearXNG, the speech service respectively) are actually
// reachable, NEURAL LOAD / MODEL TEMP read genuine GPU utilization and
// temperature, and MESH_GEN combines Fusion bridge reachability with
// gpuExclusiveTaskRunning (offline/idle/generating — see the frontend for
// how those combine). Uses isServiceHealthy directly rather than
// ensureFusionBridgeAvailable() — that function auto-launches Fusion if
// it's not running, which would make this 3-second-polled endpoint launch
// Fusion 360 (and block for up to 60s) just from having the HUD open.
// How the 3D model or picture being made is going, or null — for the
// Telegram bridge, which otherwise wouldn't see a new message until the job
// it's waiting on is done.
app.get('/api/job-status', (_, res) => {
  res.json({ status: runningJob ? jobStatusReply(runningJob) : null });
});

// --- Preflight (preflight.ts): a read-only checklist of the real, running Noah ---
const PREFLIGHT_LOG = path.join(__dirname, "logs", "preflight.log");
const STARTUP_NOTICE_LIFETIME_MS = 30 * 60 * 1000;
let pendingStartupNotice: { text: string; at: number } | null = null;

function preflightConfig(): PreflightConfig {
  return {
    baseUrl: `http://127.0.0.1:${PORT}`,
    ollamaBase: OLLAMA_URL.replace(/\/api\/generate$/, ""),
    searxngUrl: SEARXNG_URL,
    speechUrl: SPEECH_SERVICE_URL,
    visionUrl: VISION_SERVICE_URL,
    speechExpected: SPEECH_SERVICE_AUTOSTART,
    visionExpected: isVisionEnabled(),
    chatModel: CHAT_MODEL,
    codeModel: CODE_MODEL,
    publicDir: path.join(__dirname, "public"),
    dataDirs: [path.join(__dirname, "memories", "history"), path.join(__dirname, "logs")],
    historyFile: path.join(__dirname, HISTORY_FILE),
  };
}

// Every run is written to logs/preflight.log, so there's a record of when something started failing.
async function runAndLogPreflight(source: string) {
  const results = await runPreflight(preflightConfig());
  appendLog(PREFLIGHT_LOG, logText(results, new Date(), source));
  console.log(`[preflight] ${source}: ${summaryLine(results)}${problemsOf(results).map(p => `\n  ${p.status.toUpperCase()} ${p.name}: ${p.detail}`).join("")}`);
  return results;
}

app.get('/api/preflight', async (_, res) => {
  const results = await runAndLogPreflight("manual");
  res.json({ results, summary: summaryLine(results) });
});

// A saved research report as a page. The text is escaped by reportPage and the page runs no scripts.
app.get('/reports/:name', (req, res) => {
  const markdown = readReport(REPORTS_DIR, req.params.name);
  if (markdown === null) return res.status(404).type("text/plain").send("No report with that name.");
  res.setHeader("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'");
  res.type("html").send(reportPage(markdown, titleOf(markdown, req.params.name)));
});

// The globe (God's Eye View, a separate program next to Noah's folder; see globe.ts). Noah starts it when the
// GLOBE button is pressed and the page shows it in a panel (a frame; only Noah's own page may frame it). It is stopped when Noah quits.
const globe = createGlobe({ dir: globeDir(process.env, __dirname), noahPort: PORT, log: line => console.log(line) });
app.get('/api/globe', async (_req, res) => { res.json(await globe.status()); });
app.post('/api/globe/open', async (_req, res) => { res.json(await globe.open()); });
// The globe's API keys: which are filled in (names only, never values), and opening its .env in Notepad so you
// type them yourself. Keys never go through Noah or his page.
app.get('/api/globe/keys', (_req, res) => {
  const dir = globeDir(process.env, __dirname);
  if (!checkInstalled(dir).ok) { res.json({ installed: false, keys: [] }); return; }
  res.json({ installed: true, ...keyStatus(dir) });
});
app.post('/api/globe/keys/open', (_req, res) => {
  const dir = globeDir(process.env, __dirname);
  if (!checkInstalled(dir).ok) { res.status(409).json({ ok: false, error: "The globe isn't installed." }); return; }
  const made = ensureKeysFile(dir);
  if (!made.ok) { res.status(500).json({ ok: false, error: `Couldn't make the keys file: ${made.error}` }); return; }
  openKeysFile(made.file);
  res.json({ ok: true, file: made.file, created: made.created });
});

// API: the private-mode audit. Which outside hosts the server has contacted (host names and counts only),
// which outside addresses the page itself loads from, and which of Noah's processes hold an open connection
// to anything beyond this PC right now. Read-only; nothing here sends anything anywhere.
app.get('/api/privacy-audit', async (_req, res) => {
  try {
    res.json(await buildReport(__dirname));
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : "The audit failed." });
  }
});

app.get('/api/hud-metrics', async (_, res) => {
  const [ollamaHealthy, searxngHealthy, speechHealthy, fusionHealthy] = await Promise.all([
    isServiceHealthy(OLLAMA_URL.replace(/\/api\/generate$/, "/api/version")),
    isServiceHealthy(`${SEARXNG_URL}/healthz`),
    isServiceHealthy(`${SPEECH_SERVICE_URL}/health`),
    isServiceHealthy(`${FUSION_BRIDGE_URL}/health`)
  ]);

  const services = { ollama: ollamaHealthy, searxng: searxngHealthy, speech: speechHealthy };
  const healthyCount = Object.values(services).filter(Boolean).length;
  const coreIntegrityPercent = (healthyCount / Object.keys(services).length) * 100;

  // Soft-fail, same as every health check above — if the vision service is
  // down or disabled (its default), this endpoint must not break the HUD.
  // The greeting text is built here, not on the frontend, so it's identical
  // whether it ends up spoken, displayed, or read back from history later.
  let proactiveGreeting: string | null = null;
  try {
    const eventRes = await fetch(`${VISION_SERVICE_URL}/pending-event`, { signal: AbortSignal.timeout(1500) });
    if (eventRes.ok) {
      const event = await eventRes.json() as { type: "known" | "unknown"; name: string | null } | null;
      if (event) {
        proactiveGreeting = event.type === "known"
          ? `Welcome back, ${event.name}!`
          : "Someone I don't recognize just showed up.";
        if (!requestInFlight) startNewSessionIfNewDay();
        conversationHistory.push(`Assistant: ${proactiveGreeting}`);
        saveHistory();
      }
    }
  } catch {
    // Vision service unreachable — nothing to announce this tick.
  }

  // The startup check's message, shown once by whichever page asks first (and dropped if nobody did for half an hour).
  let startupNoticeText: string | null = null;
  if (pendingStartupNotice) {
    if (Date.now() - pendingStartupNotice.at <= STARTUP_NOTICE_LIFETIME_MS) startupNoticeText = pendingStartupNotice.text;
    pendingStartupNotice = null;
  }

  res.json({
    ...(startupNoticeText ? { startupNotice: startupNoticeText } : {}),
    coreIntegrityPercent,
    generating: gpuExclusiveTaskRunning,
    // A web search or tool call is running, or a long job (picture, 3D model); the page's orb shows it.
    toolsBusy: toolsBusy() || runningJob !== null,
    fusionAvailable: fusionHealthy,
    services,
    printer: { installed: isBambuConnectInstalled() },
    gpu: await getGpuStats(),
    proactiveGreeting,
    agentProgress: getAgentProgress()
  });
});

// API: agent mode's plan preview — a rough, human-readable approach for the
// user to review before committing to an unsupervised run (see agent.ts's
// file header for why oversight has to happen here, before a run starts,
// rather than mid-run). No lock needed: a single quick LLM call with no
// side effects, same reasoning as /api/models/overview not needing
// requestInFlight either.
app.post('/api/agent/plan', async (req, res) => {
  const { goal } = req.body as { goal?: string };
  if (!goal) return res.status(400).json({ error: "goal is required." });
  const plan = await previewAgentPlan(goal);
  res.json({ plan });
});

// API: agent mode's real, adaptive execution — runs to completion
// unsupervised once called. Shares requestInFlight with /api/chat: it's
// long-running and calls the same Ollama instance, so a concurrent chat
// message and an agent run stepping on each other is exactly the kind of
// collision that lock already exists to prevent (same as mesh generation
// already blocking /api/chat under it for up to 45 minutes).
app.post('/api/agent/run', async (req, res) => {
  const { goal } = req.body as { goal?: string };
  if (!goal) return res.status(400).json({ error: "goal is required." });

  if (requestInFlight) {
    return res.status(429).json({ error: "Still processing the previous message — please wait." });
  }
  requestInFlight = true;
  runningJob = null;

  try {
    const result = await runAgent(goal);
    res.json(result);
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  } finally {
    requestInFlight = false;
  }
});

// API: the system panel's model-recommendation section — real pulled-model
// data (buildModelRecommendationData, shared with the chat intent) plus a
// short LLM-generated pros/cons blurb for each candidate versus CHAT_MODEL
// (the model actually used for a plain chat turn). The pros/cons layer is
// enrichment, not core data: if the LLM call fails or returns unparseable
// JSON, `analysis` comes back null and the frontend still renders the real
// model list with fit badges — matching this file's established "never
// fail hard over an optional layer" convention (e.g. listPulledModels()
// returning [] rather than throwing).
// MUST be registered before /api/models/:id below — Express matches routes
// in registration order, and :id matches any literal segment (including
// "overview"), so the wildcard route would otherwise swallow this one.
app.get('/api/models/overview', async (_, res) => {
  const gpu = await getGpuStats();
  const pulled = await listPulledModels();
  const recommendation = buildModelRecommendationData(pulled, gpu);

  // Deliberately excludes `suggestions` — confirmed live that including
  // both pulled models and the full suggestion table (17 candidates total
  // on a typical setup) produced consistently truncated/malformed JSON
  // within a reasonable num_predict budget. Pros/cons for models you'd
  // actually compare against (already pulled) is the higher-value case
  // anyway; suggestions still show in the list, just without this layer.
  //
  // Also excludes CODE_MODEL, not just CHAT_MODEL — confirmed live this was
  // producing a genuinely misleading result: Noah already auto-routes every
  // complex/coding turn to CODE_MODEL (isComplex), but the pros/cons text
  // framed it as "significantly more capable... consider it" like a fresh
  // suggestion, with no indication it's already in active use for exactly
  // that reason. A model that's already one of Noah's two active roles gets
  // a plain badge in the UI instead (see codeModel below) rather than an
  // LLM-generated "you should get this" pitch for something already running.
  const candidates = recommendation.pulled
    .filter(m => m.name !== CHAT_MODEL && m.name !== CODE_MODEL)
    .map(m => ({ name: m.name, detail: `${m.sizeGB.toFixed(1)}GB, already pulled, ${m.fits === false ? "exceeds your VRAM" : "fits your VRAM"}` }));

  let analysis: { model: string; pros: string[]; cons: string[] }[] | null = null;
  if (candidates.length > 0) {
    const analysisPrompt = `Noah's default day-to-day chat model is "${CHAT_MODEL}", and its complex/coding-task model (automatically used for harder requests, not something the user has to switch to) is "${CODE_MODEL}". For each of the following candidate models, give 1-3 short pros and 1-3 short cons versus ${CHAT_MODEL} specifically (quality, speed, size/VRAM cost, use-case fit). Candidates:\n${candidates.map(c => `- ${c.name} (${c.detail})`).join("\n")}\n\nReply with ONLY a JSON array, no other text, in exactly this shape: [{"model": "name", "pros": ["..."], "cons": ["..."]}, ...] — one entry per candidate listed above, using its exact name.`;
    // Non-deterministic output (temperature 0.3) occasionally comes back as
    // near-valid-but-malformed JSON (confirmed live: a missing closing
    // bracket on the last "cons" array) — one retry is cheap and usually
    // produces a parseable result on the second attempt; if both fail,
    // `analysis` stays null and the model cards render without pros/cons,
    // per the established "enrichment, not core data" fallback.
    for (let attempt = 0; attempt < 2 && analysis === null; attempt++) {
      try {
        const raw = await callOllamaModel(analysisPrompt, 600, CHAT_MODEL, 45000);
        const jsonMatch = raw.match(/\[[\s\S]*\]/);
        if (jsonMatch) {
          const parsed = JSON.parse(jsonMatch[0]);
          if (Array.isArray(parsed)) {
            // Confirmed live: the prompt's candidate list is a request, not
            // a hard constraint — the model sometimes includes CHAT_MODEL/
            // CODE_MODEL anyway (the exact "you should get this" framing
            // this endpoint exists to avoid for a model already in active
            // use) and occasionally duplicates an entry. Enforced here
            // rather than trusted from the prompt alone, same lesson as
            // the fits/exceeds-VRAM labeling earlier this session.
            const seen = new Set<string>();
            analysis = parsed.filter((a: any) =>
              a?.model && a.model !== CHAT_MODEL && a.model !== CODE_MODEL && !seen.has(a.model) && seen.add(a.model)
            );
          }
        }
      } catch (err: any) {
        console.warn(`Model overview pros/cons generation failed on attempt ${attempt + 1} (non-fatal):`, err.message);
      }
    }
  }

  res.json({ currentModel: CHAT_MODEL, codeModel: CODE_MODEL, hardware: gpu, ...recommendation, analysis });
});

// API: returns a model's current info by id — used by the frontend instead
// of trusting a URL baked into a chat message's button at creation time,
// since /save below can rename the file out from under that URL later.
app.get('/api/models/:id', (req, res) => {
  const entry = loadModelsIndex().find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Model not found — it may already have been pruned or discarded." });
  res.json({
    success: true, id: entry.id, subject: entry.subject, url: `/generated-models/${entry.filename}`, saved: entry.saved,
    editable: !!entry.editable, canUndo: !!entry.canUndo, size: entry.info ? sizeText(entry.info) : null,
    pieces: entry.editable ? (entry.info?.pieces ?? null) : null
  });
});

// An exploded view of a model you brought in: each separate piece pulled out from the middle, in its own
// colour, built on demand from the model's work mesh (image23d/model_tool.py "explode") and cached beside it
// until the model is edited. Only a picture for the viewer: the model itself is never changed.
app.get('/api/models/:id/exploded.glb', async (req, res) => {
  const entry = loadModelsIndex().find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ error: "Model not found — it may already have been pruned or discarded." });
  const work = workMesh(entry.id);
  if (!entry.editable || !fs.existsSync(work)) return res.status(400).json({ error: "Only models you brought in can be pulled apart." });
  const amount = Math.max(0.1, Math.min(2, Number(req.query.amount) || 0.6));
  const out = path.join(workFolder(entry.id), `exploded-${Math.round(amount * 100)}.glb`);
  const stale = !fs.existsSync(out) || fs.statSync(out).mtimeMs < fs.statSync(work).mtimeMs;
  if (stale) {
    const made = await modelTool(["explode", work, out, `amount=${amount}`]);
    if (!made.ok) return res.status(400).json({ error: made.error ?? "I couldn't pull that model apart." });
  }
  res.type("model/gltf-binary").sendFile(out);
});

// API: exempts a generated model from the MAX_UNSAVED_MODELS rotation —
// the "SAVE" button in the model viewer panel. Also renames the file from
// its generation-time timestamp to something derived from the subject
// (e.g. rubber-duck.glb), purely so the file means something if you ever
// go looking for it directly outside the app — nothing in the UI itself
// shows the raw filename.
app.post('/api/models/:id/save', (req, res) => {
  const entries = loadModelsIndex();
  const entry = entries.find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Model not found — it may already have been pruned or discarded." });

  const baseSlug = slugify(entry.subject);
  let newFilename = `${baseSlug}.glb`;
  let suffix = 2;
  while (
    entries.some(e => e.id !== entry.id && e.filename === newFilename) ||
    (newFilename !== entry.filename && fs.existsSync(path.join(MODELS_DIR, newFilename)))
  ) {
    newFilename = `${baseSlug}-${suffix}.glb`;
    suffix++;
  }

  if (newFilename !== entry.filename) {
    try {
      fs.renameSync(path.join(MODELS_DIR, entry.filename), path.join(MODELS_DIR, newFilename));
      if (fs.existsSync(partsFileFor(entry.filename))) fs.renameSync(partsFileFor(entry.filename), partsFileFor(newFilename));
      entry.filename = newFilename;
    } catch (err: any) {
      console.error("Failed to rename saved model file:", err.message);
      // Not fatal — still mark it saved under its existing filename rather
      // than losing the save entirely over a cosmetic rename failing.
    }
  }

  entry.saved = true;
  saveModelsIndex(entries);
  res.json({ success: true, url: `/generated-models/${entry.filename}` });
});

// API: immediately deletes a generated model — the "DISCARD" button.
app.delete('/api/models/:id', (req, res) => {
  const entries = loadModelsIndex();
  const entry = entries.find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Model not found — it may already have been pruned or discarded." });
  removeViewerFile(entry.filename, (err) => {
    if (err) console.error("Failed to delete discarded model file:", entry.filename, err.message);
  });
  dropPendingPrintFor(entry.id);
  if (entry.editable) fs.rm(workFolder(entry.id), { recursive: true, force: true }, () => {});
  saveModelsIndex(entries.filter(e => e.id !== req.params.id));
  res.json({ success: true });
});

// API: a 3D model the user brings in (STL, OBJ, GLB, PLY...). The body is the raw
// file; the name comes in the query. Noah keeps his own copy, converts it for the
// viewer and checks it, and from then on it can be edited in chat.
app.post('/api/models/upload', express.raw({ type: '*/*', limit: '300mb' }), async (req, res) => {
  const named = safeModelName(String(req.query.name ?? ""));
  if (!named) return res.status(400).json({ error: `I can open ${MODEL_EXTENSIONS.join(", ")} files.` });
  if (!Buffer.isBuffer(req.body) || req.body.length === 0) return res.status(400).json({ error: "That file is empty." });
  const problem = modelToolProblem();
  if (problem) return res.status(503).json({ error: problem });

  const id = randomUUID();
  const viewerName = newViewerName();
  const cleanUp = () => {
    fs.rmSync(workFolder(id), { recursive: true, force: true });
    fs.rmSync(path.join(MODELS_DIR, viewerName), { force: true });
    fs.rmSync(partsFileFor(viewerName), { force: true });
  };
  try {
    fs.mkdirSync(workFolder(id), { recursive: true });
    fs.mkdirSync(MODELS_DIR, { recursive: true });
    const original = path.join(workFolder(id), `original${named.ext}`);
    fs.writeFileSync(original, req.body);

    const r = await modelTool(["import", original, workMesh(id), path.join(MODELS_DIR, viewerName)]);
    if (!r.ok || !r.info) {
      cleanUp();
      const why = /lxml/.test(r.error ?? "")
        ? "3MF files need one more Python package (lxml) that isn't installed yet."
        : (r.error ?? "I couldn't read that file.");
      return res.status(422).json({ error: why });
    }

    const entry: GeneratedModelEntry = {
      id, subject: named.base, filename: viewerName, createdAt: new Date().toISOString(),
      saved: true, editable: true, canUndo: false, info: r.info,
    };
    const entries = loadModelsIndex();
    entries.push(entry);
    saveModelsIndex(entries);
    res.json({ success: true, id, url: viewerUrl(entry), subject: entry.subject, description: describeModel(r.info), size: sizeText(r.info) });
  } catch (err: any) {
    console.error("Model upload failed:", err);
    cleanUp();
    res.status(500).json({ error: `Couldn't load that model: ${err.message}` });
  }
});

// API: the model as a file for the slicer or another program, in its own units
// (millimetres). Only models the user brought in, whose real mesh Noah keeps.
app.get('/api/models/:id/export', async (req, res) => {
  const entry = loadModelsIndex().find(e => e.id === req.params.id);
  if (!entry || !entry.editable || !fs.existsSync(workMesh(entry.id))) {
    return res.status(404).json({ error: "Model not found, or it isn't one you brought in." });
  }
  const format = String(req.query.format ?? "stl").toLowerCase();
  if (!["stl", "obj", "ply", "glb"].includes(format)) return res.status(400).json({ error: "Formats: stl, obj, ply, glb." });
  fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
  const out = path.join(IMAGE23D_TMP_DIR, `${entry.id}-export.${format}`);
  const r = await modelTool(["export", workMesh(entry.id), out]);
  if (!r.ok) return res.status(500).json({ error: r.error ?? "Couldn't export that model." });
  res.download(out, `${slugify(entry.subject)}.${format}`, () => fs.rm(out, { force: true }, () => {}));
});

// API: puts back the model from before its last edit (the viewer's UNDO button).
app.post('/api/models/:id/undo', async (req, res) => {
  const entry = loadModelsIndex().find(e => e.id === req.params.id);
  if (!entry || !entry.editable) return res.status(404).json({ error: "Model not found." });
  if (!(await undoModelEdit(entry))) return res.status(409).json({ error: "There's nothing to undo on this model." });
  res.json({ success: true });
});

// API: real, live GPU stats for the system panel's hardware section —
// same getGpuStats() the chat-based "what's my GPU" intent uses, just as a
// plain REST endpoint the frontend can poll on panel-open without needing
// to phrase a chat message.
app.get('/api/hardware', async (_, res) => {
  res.json({ gpu: await getGpuStats() });
});

// API: the system panel's live comparison section — same runModelComparison
// the chat-based "compare X and Y on: ..." intent uses, but with the model
// names and prompt supplied directly by the UI instead of extracted from a
// natural-language message. No auto-pull, matching the chat feature's
// behavior — a model not already on disk is a clean rejection, not a
// multi-GB/multi-minute pull blocking the request.
app.post('/api/models/compare', async (req, res) => {
  const { modelA, modelB, prompt } = req.body as { modelA?: string; modelB?: string; prompt?: string };
  if (!modelA || !modelB || !prompt) {
    return res.status(400).json({ error: "modelA, modelB, and prompt are all required." });
  }

  const pulled = await listPulledModels();
  const pulledNames = new Set(pulled.map(m => m.name));
  const missing = [modelA, modelB].filter(m => !pulledNames.has(m));
  if (missing.length > 0) {
    return res.status(400).json({ error: `Not pulled: ${missing.join(", ")}`, available: pulled.map(m => m.name) });
  }

  const comparison = await runModelComparison(modelA, modelB, prompt);
  res.json({ comparison });
});

app.get('/api/images/:id', (req, res) => {
  const entry = loadImagesIndex().find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Image not found — it may already have been pruned or discarded." });
  res.json({ success: true, id: entry.id, subject: entry.subject, url: `/generated-images/${entry.filename}`, saved: entry.saved });
});

// API: exempts a generated image from the MAX_UNSAVED_IMAGES rotation —
// the "SAVE" button under a generated image in chat. Same rename-to-slug
// behavior as the model save endpoint, same reasoning.
app.post('/api/images/:id/save', (req, res) => {
  const entries = loadImagesIndex();
  const entry = entries.find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Image not found — it may already have been pruned or discarded." });

  const baseSlug = slugify(entry.subject);
  // Camera snapshots are .jpg, generated images .png — keep whichever it is.
  const ext = path.extname(entry.filename) || ".png";
  let newFilename = `${baseSlug}${ext}`;
  let suffix = 2;
  while (
    entries.some(e => e.id !== entry.id && e.filename === newFilename) ||
    (newFilename !== entry.filename && fs.existsSync(path.join(IMAGES_DIR, newFilename)))
  ) {
    newFilename = `${baseSlug}-${suffix}${ext}`;
    suffix++;
  }

  if (newFilename !== entry.filename) {
    try {
      fs.renameSync(path.join(IMAGES_DIR, entry.filename), path.join(IMAGES_DIR, newFilename));
      entry.filename = newFilename;
    } catch (err: any) {
      console.error("Failed to rename saved image file:", err.message);
    }
  }

  entry.saved = true;
  saveImagesIndex(entries);
  res.json({ success: true, url: `/generated-images/${entry.filename}` });
});

// API: immediately deletes a generated image — the "DISCARD" button.
app.delete('/api/images/:id', (req, res) => {
  const entries = loadImagesIndex();
  const entry = entries.find(e => e.id === req.params.id);
  if (!entry) return res.status(404).json({ success: false, error: "Image not found — it may already have been pruned or discarded." });
  fs.rm(path.join(IMAGES_DIR, entry.filename), { force: true }, (err) => {
    if (err) console.error("Failed to delete discarded image file:", entry.filename, err.message);
  });
  saveImagesIndex(entries.filter(e => e.id !== req.params.id));
  res.json({ success: true });
});

// API: extracts, chunks, and embeds an attached document, storing it in
// documentStore for cross-turn Q&A (see looksLikeDocumentQuestion in
// /api/chat). Base64-in-JSON, matching the existing image-attach
// convention, rather than adding multipart/multer handling for this one
// endpoint.
app.post('/api/documents/upload', async (req, res) => {
  const { base64, mimeType, fileName } = req.body ?? {};
  if (!base64 || !fileName) {
    return res.status(400).json({ error: "Missing file data." });
  }

  try {
    const text = await extractDocumentText(base64, mimeType, fileName);
    if (!text.trim()) {
      return res.status(400).json({ error: "No extractable text found in that file." });
    }
    if (text.length > MAX_DOCUMENT_CHARS) {
      return res.status(400).json({ error: `Document is too large (${text.length} characters, limit ${MAX_DOCUMENT_CHARS}).` });
    }

    const chunkStrings = chunkText(text);
    const chunks: { text: string; embedding: number[] }[] = [];
    for (const t of chunkStrings) {
      chunks.push({ text: t, embedding: await getEmbedding(t) });
    }

    const id = randomUUID();
    documentStore.set(id, { id, fileName, chunks, createdAt: new Date().toISOString() });

    if (documentStore.size > MAX_ACTIVE_DOCUMENTS) {
      const oldest = [...documentStore.values()].sort((a, b) => a.createdAt.localeCompare(b.createdAt))[0];
      documentStore.delete(oldest.id);
    }

    res.json({ documentId: id, fileName, chunkCount: chunks.length });
  } catch (err: any) {
    res.status(500).json({ error: `Failed to read document: ${err.message}` });
  }
});

// API: immediately frees a document's in-memory chunks/embeddings — the
// frontend's "remove attached document" affordance.
app.delete('/api/documents/:id', (req, res) => {
  if (!documentStore.has(req.params.id)) {
    return res.status(404).json({ success: false, error: "Document not found — it may already have been removed." });
  }
  documentStore.delete(req.params.id);
  res.json({ success: true });
});

// API: Speech-to-text — forwards recorded audio to the local Whisper service
// and returns the transcribed text. Uses express.raw() scoped to just this
// route since the body here is binary audio, not JSON.
app.post('/api/transcribe', express.raw({ type: '*/*', limit: '25mb' }), async (req, res) => {
  if (!req.body || req.body.length === 0) {
    return res.status(400).json({ error: "No audio data received." });
  }

  try {
    const contentType = req.headers['content-type'] || 'audio/webm';
    const blob = new Blob([req.body], { type: contentType });
    const formData = new FormData();
    formData.append('file', blob, 'audio.webm');

    const response = await fetch(`${SPEECH_SERVICE_URL}/transcribe`, {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(`Speech service returned ${response.status}: ${detail}`);
    }

    const data = await response.json() as { text: string; language?: string; speaker?: VoiceClip["speaker"] & { clip_id: string; seconds: number } | null };
    // Held for the chat message that follows. Telegram voice notes are the
    // owner's phone, not the room's mic — not matched or learned from.
    lastTranscript = req.headers['x-noah-source'] !== 'telegram' ? { text: data.text, at: Date.now() } : null;
    lastVoiceClip = data.speaker && req.headers['x-noah-source'] !== 'telegram'
      ? { text: data.text, clipId: data.speaker.clip_id, seconds: data.speaker.seconds, speaker: data.speaker, at: Date.now() }
      : null;
    res.json({ text: data.text, speaker: data.speaker?.name ?? null });
  } catch (err: any) {
    console.error("Transcription failed:", err.message);
    res.status(500).json({ error: `Transcription failed: ${err.message}` });
  }
});

// API: wake word. The page listens for the name "Noah" and sends each short burst of speech it hears here, to
// be turned into text and checked for the name. Detection only: nothing is saved, no voice is learned from
// it, and a burst that arrives while another is still being read is dropped rather than queued (so a noisy
// room can't pile work onto the speech service). A burst that does contain the name is sent again through
// /api/transcribe, the same as a press of the mic button.
let wakeCheckBusy = false;
app.post('/api/wake', express.raw({ type: '*/*', limit: '3mb' }), async (req, res) => {
  if (!Buffer.isBuffer(req.body) || req.body.length === 0) return res.status(400).json({ error: "No audio data received." });
  if (wakeCheckBusy) return res.json({ text: "", busy: true });
  wakeCheckBusy = true;
  try {
    const form = new FormData();
    form.append('file', new Blob([new Uint8Array(req.body)], { type: 'audio/wav' }), 'wake.wav');
    const response = await fetch(`${SPEECH_SERVICE_URL}/wake`, { method: 'POST', body: form, signal: AbortSignal.timeout(15000) });
    if (!response.ok) return res.status(502).json({ error: `The speech service answered ${response.status}.` });
    const data = await response.json() as { text?: string };
    res.json({ text: typeof data.text === "string" ? data.text : "" });
  } catch (err: any) {
    res.status(502).json({ error: `Couldn't reach the speech service: ${err.message}` });
  } finally {
    wakeCheckBusy = false;
  }
});

// API: "what song is this?" — a short recording (the page's raw microphone clip as WAV, or a Telegram
// voice note) goes to the Shazam helper, or AudD if that isn't there or breaks (songs.ts). Nothing is saved; the answer goes into the conversation so
// follow-ups ("who else sings that?") work.
app.post('/api/song', express.raw({ type: '*/*', limit: '12mb' }), async (req, res) => {
  if (!req.body || req.body.length === 0) {
    return res.status(400).json({ error: "No audio data received." });
  }
  const tag = req.headers['x-noah-source'] === 'telegram' ? " (Telegram)" : "";
  const mime = String(req.headers['content-type'] || 'audio/wav').split(';')[0];
  const outcome = await identifySong(req.body, mime, { token: process.env.AUDD_API_TOKEN, shazam: shazamHelper() });
  const response = songReply(outcome);
  console.log(`[song] ${req.body.length} bytes of ${mime}: ${outcome.ok ? `matched "${outcome.song.title}" via ${outcome.via}` : `no result (${outcome.kind}${outcome.detail ? `: ${outcome.detail}` : ""})`}`);
  conversationHistory.push(`Assistant${tag}: ${response}`);
  saveHistory();
  res.json({ response, ...(outcome.ok ? { song: outcome.song } : {}) });
});

// API: Text-to-speech — forwards text to the local Piper service and streams
// back the resulting WAV audio.
app.post('/api/speak', async (req, res) => {
  const { text, format, voice, speed } = req.body as { text?: string; format?: "wav" | "ogg"; voice?: string; speed?: number };
  if (!text || !text.trim()) {
    return res.status(400).json({ error: "text is required." });
  }

  // Voice/speed from Settings apply everywhere (web UI and Telegram); an
  // explicit voice/speed in the request (the Settings preview button) wins.
  const effectiveVoice = voice ?? noahSettings.voice;
  const effectiveSpeed = speed ?? noahSettings.speed;

  try {
    const response = await fetch(`${SPEECH_SERVICE_URL}/speak`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        ...(format ? { format } : {}),
        ...(effectiveVoice ? { voice: effectiveVoice } : {}),
        ...(typeof effectiveSpeed === "number" ? { speed: effectiveSpeed } : {})
      })
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(`Speech service returned ${response.status}: ${detail}`);
    }

    const audioBuffer = Buffer.from(await response.arrayBuffer());
    // Defaults to wav (existing web UI behavior, unchanged) — must match
    // whatever format was actually requested, since Telegram voice notes
    // need an accurate audio/ogg label, not a hardcoded audio/wav one.
    res.set('Content-Type', format === 'ogg' ? 'audio/ogg' : 'audio/wav');
    res.send(audioBuffer);
  } catch (err: any) {
    console.error("Speech synthesis failed:", err.message);

    if (!speechServiceProcess) {
      console.warn("[speech] Speech service process is down — attempting to restart it.");
      startSpeechService().catch(e => console.error("[speech] Restart attempt failed:", e));
    }

    res.status(500).json({ error: `Speech synthesis failed: ${err.message}` });
  }
});

// API: Noah-wide settings for the Settings panel (voice, speed, camera).
async function fetchVoiceCatalog(): Promise<{ voices: string[]; default_voice: string; default_speed: number; min_speed: number; max_speed: number } | null> {
  try {
    const r = await fetch(`${SPEECH_SERVICE_URL}/voices`, { signal: AbortSignal.timeout(2000) });
    return r.ok ? await r.json() as any : null;
  } catch {
    return null;
  }
}

async function buildSettingsResponse() {
  const [voiceCatalog, visionRunning, cameras] = await Promise.all([
    fetchVoiceCatalog(),
    isVisionServiceRunning(),
    listCameras()
  ]);
  return {
    email: { enabled: noahSettings.emailEnabled === true, found: findInboxes(process.env).length > 0 },
    voice: {
      selected: noahSettings.voice ?? null,     // null = speech service default
      speed: noahSettings.speed ?? null,
      catalog: voiceCatalog                     // null when the speech service is down
    },
    vision: {
      enabled: isVisionEnabled(),
      running: visionRunning,
      cameraIndex: currentCameraIndex(),
      cameras
    }
  };
}

app.get('/api/settings', async (_req, res) => {
  res.json(await buildSettingsResponse());
});

let settingsUpdateInFlight = false;

interface NoahSettingsPatch { voice?: string | null; speed?: number | null; visionEnabled?: boolean; cameraIndex?: number; emailEnabled?: boolean }

// Shared by the Settings panel (POST /api/settings) and chat requests like
// "turn the camera off". Validates everything into a copy first, so a bad
// field leaves nothing half-applied; null resets a setting to the .env
// default. Returns an error (with HTTP status) or null on success.
async function applyNoahSettingsPatch(body: NoahSettingsPatch): Promise<{ status: number; error: string } | null> {
  if (settingsUpdateInFlight) {
    return { status: 429, error: "Still applying the previous change — try again in a moment." };
  }
  settingsUpdateInFlight = true;

  try {
    const next: NoahSettings = { ...noahSettings };
    if (body.voice !== undefined) {
      if (body.voice === null || body.voice === "") {
        delete next.voice;
      } else {
        const catalog = await fetchVoiceCatalog();
        if (!catalog) return { status: 503, error: "The speech service isn't running, so the voice can't be changed right now." };
        if (!catalog.voices.includes(body.voice)) return { status: 400, error: `Unknown voice '${body.voice}'.` };
        next.voice = body.voice;
      }
    }

    if (body.speed !== undefined) {
      if (body.speed === null) {
        delete next.speed;
      } else if (typeof body.speed !== "number" || !isFinite(body.speed) || body.speed < 0.5 || body.speed > 2) {
        return { status: 400, error: "speed must be between 0.5 and 2." };
      } else {
        next.speed = Math.round(body.speed * 100) / 100;
      }
    }

    const wasEnabled = isVisionEnabled();
    const oldCamera = currentCameraIndex();

    if (body.visionEnabled !== undefined) {
      if (typeof body.visionEnabled !== "boolean") return { status: 400, error: "visionEnabled must be true or false." };
      next.visionEnabled = body.visionEnabled;
    }

    if (body.cameraIndex !== undefined) {
      if (!Number.isInteger(body.cameraIndex) || body.cameraIndex < 0 || body.cameraIndex > 9) {
        return { status: 400, error: "cameraIndex must be a whole number from 0 to 9." };
      }
      next.cameraIndex = body.cameraIndex;
    }

    if (body.emailEnabled !== undefined) {
      if (typeof body.emailEnabled !== "boolean") return { status: 400, error: "emailEnabled must be true or false." };
      next.emailEnabled = body.emailEnabled;
      if (body.emailEnabled) void mailDesk.warm();
    }

    // All valid — commit.
    noahSettings = next;
    saveNoahSettings();

    // Apply camera changes live.
    const nowEnabled = isVisionEnabled();
    if (wasEnabled && !nowEnabled) {
      await stopVisionServiceFully();
    } else if (!wasEnabled && nowEnabled) {
      await startVisionService();
    } else if (nowEnabled && currentCameraIndex() !== oldCamera) {
      await restartVisionService();
    }
    return null;
  } finally {
    settingsUpdateInFlight = false;
  }
}

app.post('/api/settings', async (req, res) => {
  try {
    const failure = await applyNoahSettingsPatch(req.body as NoahSettingsPatch);
    if (failure) return res.status(failure.status).json({ error: failure.error });
    res.json(await buildSettingsResponse());
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

// --- Changing settings by asking Noah ("talk a bit faster", "turn the
// camera off", "use my headset mic") ---
// Voice, speed and camera are Noah-wide and applied here on the server.
// Mic, speaker, interrupting and spoken replies belong to the browser
// window (localStorage), so they're sent back with the reply as
// `clientSettings` for the window to apply — which also means they can't
// be changed from Telegram.

// SETTINGS_TOPIC_PATTERN/SETTINGS_REQUEST_PATTERN (backgroundPrompts.ts) are a
// broad first pass: the model call below makes the real decision, and
// anything it says isn't a settings change carries on as normal chat.
// Relative speed wording, used to correct the model when it answers a
// "talk faster" with an absolute number (seen live: it returned 1).
const SPEED_FASTER_PATTERN = /\b(faster|quicker|more quickly|speed (it )?up)\b/i;
const SPEED_SLOWER_PATTERN = /\b(slower|more slowly|slow (it )?down)\b/i;

interface ClientSettingsChanges {
  mic?: string;               // words naming the device, or "default"
  speaker?: string;           // same
  interrupt?: boolean;
  interruptSensitivity?: "more" | "less";
  spokenReplies?: "always" | "never" | "mic";
}

interface ParsedSettingsRequest {
  voice?: string;                         // a catalog id, or "default"
  speed?: number | "faster" | "slower" | "default";
  camera?: boolean;
  client: ClientSettingsChanges;
}

async function parseSettingsRequest(message: string): Promise<ParsedSettingsRequest | null> {
  if (!SETTINGS_TOPIC_PATTERN.test(message) || !SETTINGS_REQUEST_PATTERN.test(message)) return null;

  const catalog = await fetchVoiceCatalog();
  const voiceList = catalog ? catalog.voices.map(v => `${v} = ${describeVoice(v)}`).join("; ") : "(speech service not running — voice can't change)";
  const currentVoice = noahSettings.voice ?? catalog?.default_voice ?? "unknown";
  const currentSpeed = noahSettings.speed ?? catalog?.default_speed ?? 1;

  const prompt = settingsPrompt({ message, voiceList, currentVoice, currentSpeed, cameraOn: isVisionEnabled() });

  try {
    const raw = await callOllamaModel(prompt, 200, CHAT_MODEL, 30000, 0);
    const parsed = JSON.parse(raw.match(/\{[\s\S]*\}/)?.[0] ?? "{}");
    if (parsed.settings !== true || !parsed.changes || typeof parsed.changes !== "object") return null;
    const c = parsed.changes;
    const result: ParsedSettingsRequest = { client: {} };

    if (typeof c.voice === "string") {
      const v = c.voice.trim();
      if (v === "default" || (catalog && catalog.voices.includes(v))) result.voice = v;
    }
    if (typeof c.speed === "number" && isFinite(c.speed)) result.speed = Math.min(2, Math.max(0.5, c.speed));
    else if (c.speed === "faster" || c.speed === "slower" || c.speed === "default") result.speed = c.speed;
    // No number in the message means the user asked for a relative change,
    // whatever the model returned.
    if (result.speed !== undefined && result.speed !== "default" && !/\d/.test(message)) {
      if (SPEED_FASTER_PATTERN.test(message)) result.speed = "faster";
      else if (SPEED_SLOWER_PATTERN.test(message)) result.speed = "slower";
    }
    if (typeof c.camera === "boolean") result.camera = c.camera;
    if (typeof c.mic === "string" && c.mic.trim()) result.client.mic = c.mic.trim().slice(0, 60);
    if (typeof c.speaker === "string" && c.speaker.trim()) result.client.speaker = c.speaker.trim().slice(0, 60);
    if (typeof c.interrupt === "boolean") result.client.interrupt = c.interrupt;
    if (c.interruptSensitivity === "more" || c.interruptSensitivity === "less") result.client.interruptSensitivity = c.interruptSensitivity;
    if (c.spokenReplies === "always" || c.spokenReplies === "never" || c.spokenReplies === "mic") result.client.spokenReplies = c.spokenReplies;

    const anything = result.voice !== undefined || result.speed !== undefined || result.camera !== undefined || Object.keys(result.client).length > 0;
    console.log("[settings] Parsed settings request:", JSON.stringify(result));
    return anything ? result : null;
  } catch (err: any) {
    console.warn("[settings] Settings request parsing failed (treating as normal chat):", err.message);
    return null;
  }
}

// Applies the server-side part and writes Noah's reply. The reply only
// claims what actually changed; window-side changes are described as being
// passed to the window, which reports back if one can't be applied (e.g. no
// matching device).
async function applyChatSettingsRequest(req: ParsedSettingsRequest, fromTelegram: boolean): Promise<{ reply: string; clientSettings: ClientSettingsChanges | null }> {
  const lines: string[] = [];
  const patch: NoahSettingsPatch = {};
  const catalog = await fetchVoiceCatalog();

  if (req.voice !== undefined) patch.voice = req.voice === "default" ? null : req.voice;
  if (req.speed !== undefined) {
    const current = noahSettings.speed ?? catalog?.default_speed ?? 1;
    patch.speed = req.speed === "default" ? null
      : req.speed === "faster" ? Math.min(2, current + 0.15)
      : req.speed === "slower" ? Math.max(0.5, current - 0.15)
      : req.speed;
  }
  if (req.camera !== undefined) patch.visionEnabled = req.camera;

  if (Object.keys(patch).length > 0) {
    const failure = await applyNoahSettingsPatch(patch);
    if (failure) {
      lines.push(`I couldn't change that: ${failure.error}`);
    } else {
      if (req.voice !== undefined) {
        const id = noahSettings.voice ?? catalog?.default_voice;
        lines.push(req.voice === "default" ? "Back to my usual voice." : `Switched my voice to ${id ? describeVoice(id) : req.voice}.`);
      }
      if (req.speed !== undefined) {
        const now = noahSettings.speed ?? catalog?.default_speed ?? 1;
        lines.push(req.speed === "default" ? `Speaking speed is back to normal (${now}x).` : `Speaking speed is now ${now.toFixed(2)}x.`);
      }
      if (req.camera !== undefined) {
        const running = await isVisionServiceRunning();
        lines.push(req.camera
          ? (running ? "Camera's on — face recognition is running." : "Camera's turned on — face recognition is starting up.")
          : "Camera's off — I'm not using it at all now.");
      }
    }
  }

  const client = req.client;
  const hasClient = Object.keys(client).length > 0;
  if (hasClient && fromTelegram) {
    lines.push("Mic, speaker, interrupting and spoken-reply settings belong to my window on your PC, so I can't change those from Telegram.");
  } else if (hasClient) {
    if (client.mic) lines.push(client.mic === "default" ? "Listening on the system default mic." : `Switching my mic to your ${client.mic}.`);
    if (client.speaker) lines.push(client.speaker === "default" ? "Playing my voice on the system default output." : `Playing my voice through your ${client.speaker}.`);
    if (client.interrupt !== undefined) lines.push(client.interrupt ? "You can interrupt me by talking again." : "I won't stop talking when you speak over me.");
    if (client.interruptSensitivity) lines.push(client.interruptSensitivity === "more" ? "I'll stop for quieter speech now." : "You'll need to speak up a bit more to interrupt me.");
    if (client.spokenReplies) lines.push({ always: "I'll read every reply out loud.", never: "I'll stick to text — no spoken replies.", mic: "I'll speak my replies after you use the mic." }[client.spokenReplies]);
  }

  return { reply: lines.join(" ") || "I couldn't work out which setting to change.", clientSettings: hasClient && !fromTelegram ? client : null };
}

// API: Enroll a face for facial recognition — forwards straight through to
// the vision service as JSON, same proxying convention as /api/transcribe
// and /api/speak above. No temp file involved (unlike saveBase64ImageToFile,
// used elsewhere for handing a path to file-based CLI tools) since this
// never leaves JSON/HTTP on either side.
app.post('/api/vision/enroll', async (req, res) => {
  const { name, base64, mimeType } = req.body as { name?: string; base64?: string; mimeType?: string };
  if (!name || !name.trim()) {
    return res.status(400).json({ error: "name is required." });
  }
  if (!base64) {
    return res.status(400).json({ error: "An attached photo is required to enroll a face." });
  }

  try {
    const response = await fetch(`${VISION_SERVICE_URL}/enroll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, base64, mimeType: mimeType ?? "" }),
      // Face detection is CPU-bound and blocks the vision service's event
      // loop for its duration — under contention (e.g. the background scan
      // loop mid-tick) confirmed directly that this can run slow. Without a
      // timeout, a slow/stuck vision service would hang this fetch
      // indefinitely, which locks the shared requestInFlight flag on
      // /api/chat's own enrollment branch below and blocks every other
      // message until it resolves.
      signal: AbortSignal.timeout(10000)
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      return res.status(response.status).json({ error: (data as any).detail || "Face enrollment failed." });
    }

    res.json(data);
  } catch (err: any) {
    console.error("Face enrollment failed:", err.message);
    res.status(500).json({
      error: `Could not reach the vision service: ${err.message}. Is the camera turned on in Settings?`
    });
  }
});

// API: Live face scan (started by "scan my face" in chat). The page polls
// status — the outline's position, the current instruction and live
// feedback ("move a little closer") — and shows the camera through stream.
app.get('/api/vision/live/status', async (_, res) => {
  try {
    const r = await visionFetch("/enroll/live/status", undefined, 2000);
    const s = r.data;
    // Waiting on "save it anyway?" — a spoken/typed "yes" answers it too.
    if (s.phase === "confirm" && pendingFaceConfirm?.kind !== "live") {
      pendingFaceConfirm = { kind: "live", name: s.name, lookalike: s.conflict?.name ?? null, createdAt: Date.now() };
    }
    // How the scan ended goes into the conversation once, so Noah knows
    // about it afterwards ("did it work?").
    // Only a scan that just ended: recordedLiveEnrollments is forgotten when
    // Noah restarts, and the vision service keeps the last scan around, so
    // an old one would otherwise be announced again after every restart.
    const justEnded = typeof s.endedSecondsAgo === "number" && s.endedSecondsAgo < 30;
    if (["done", "cancelled", "error"].includes(s.phase) && s.id && justEnded && !recordedLiveEnrollments.has(s.id)) {
      recordedLiveEnrollments.add(s.id);
      if (pendingFaceConfirm?.kind === "live") pendingFaceConfirm = null;
      if (!requestInFlight) startNewSessionIfNewDay();
      conversationHistory.push(`Assistant: ${s.message}`);
      saveHistory();
      s.announce = true;
    }
    res.json(s);
  } catch {
    res.json({ active: false, phase: "none" });
  }
});

app.get('/api/vision/live/stream', async (req, res) => {
  const controller = new AbortController();
  req.on('close', () => controller.abort());
  try {
    const upstream = await fetch(`${VISION_SERVICE_URL}/enroll/live/stream`, { signal: controller.signal });
    if (!upstream.ok || !upstream.body) return res.status(upstream.status || 502).end();
    res.setHeader('Content-Type', upstream.headers.get('content-type') ?? 'multipart/x-mixed-replace; boundary=frame');
    res.setHeader('Cache-Control', 'no-cache');
    Readable.fromWeb(upstream.body as any).on('error', () => res.end()).pipe(res);
  } catch {
    if (!res.headersSent) res.status(502).end();
  }
});

app.post('/api/vision/live/:action', async (req, res) => {
  if (req.params.action !== "confirm" && req.params.action !== "cancel") return res.status(404).end();
  if (pendingFaceConfirm?.kind === "live") pendingFaceConfirm = null;
  try {
    const r = await visionFetch(`/enroll/live/${req.params.action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ save: req.body?.save === true, name: typeof req.body?.name === "string" ? req.body.name : null })
    });
    res.status(r.status).json(r.data);
  } catch (err: any) {
    res.status(502).json({ error: err.message });
  }
});

// API: Send chat prompt to the assistant
app.use('/api/chat', traceMiddleware);
// Email (read only): the inbox copy Thunderbird keeps on this PC.
const MAIL_LIST_MARK = "(I showed a list of emails on screen. Their contents are not kept.)";
const MAIL_OPEN_MARK = "(I showed an email on screen. Its contents are not kept.)";
const mailDesk = createMailDesk({
  files: () => findInboxes(process.env),
  summarise: prompt => withPurpose("summarising your email", () => callOllamaModel(prompt, 120, CHAT_MODEL, 60000, 0.2)),
  fetcherRunning: () => new Promise<boolean>(resolve => {
    if (process.platform !== "win32") return resolve(true);
    execFile("tasklist", ["/FI", "IMAGENAME eq thunderbird.exe", "/NH"], { windowsHide: true, timeout: 5000 },
      (err, stdout) => resolve(err ? true : /thunderbird\.exe/i.test(String(stdout))));
  }),
});

if (noahSettings.emailEnabled) setTimeout(() => void mailDesk.warm(), 15_000);   // read the inbox before it's asked about

app.post('/api/chat', async (req, res) => {
  const { message: requestMessage, attachedImage, openModelId, currentDocumentId, channel, pickedPart } = req.body as {
    message: string;
    attachedImage?: { base64: string; mimeType: string } | null;
    openModelId?: string | null;
    pickedPart?: unknown;
    currentDocumentId?: string | null;
    channel?: "telegram";
  };
  // `let` only so a "yes" to Noah's offer to make something can stand in for
  // the request it accepts (see pendingGenerationOffer).
  let message = requestMessage;
  // Tags conversationHistory/archive entries by origin so a later recall can
  // be scoped to "on telegram" specifically (see CHANNEL_TRIGGER_PATTERN
  // below). Deliberately a plain string suffix, not a structured field, to
  // match this file's existing string[]-based history/archive format rather
  // than restructuring it.
  const channelTag = channel === "telegram" ? " (Telegram)" : "";
  startNewSessionIfNewDay();

  // Streamed replies (web UI only — it sends stream: true; Telegram doesn't).
  // The body becomes NDJSON lines: {"type":"delta","text":...} while the
  // model writes, {"type":"reset","status":...} when what was shown is being
  // replaced (a search or tool call happens and a follow-up answer comes),
  // then {"type":"done", ...the usual JSON body}. Nothing switches to NDJSON
  // until the first line is written, so every path that never streams
  // (early returns, errors before the model runs) still answers with plain
  // JSON — the client checks the content type. Once streaming has started,
  // res.json is redirected into that final "done" line, so all the existing
  // res.json(...) calls below keep working untouched.
  const wantsStream = req.body?.stream === true && channel !== "telegram";
  let streamStarted = false;
  function streamWrite(event: Record<string, unknown>): void {
    if (!streamStarted) {
      streamStarted = true;
      res.status(200);
      res.setHeader("Content-Type", "application/x-ndjson; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache");
      res.flushHeaders();
      res.json = ((body: Record<string, unknown>) => {
        res.end(JSON.stringify({ ...body, ...(body.error ? {} : traceFields(requestTrace)), type: "done" }) + "\n");
        return res;
      }) as typeof res.json;
    }
    if (!res.writableEnded) res.write(JSON.stringify(event) + "\n");
  }
  // Every plain JSON answer carries the "what I did" record too (the web page shows it under the reply).
  const requestTrace = currentTrace();
  const plainJson = res.json.bind(res);
  res.json = ((body: any) => plainJson(channel === "telegram" || !body || Array.isArray(body) || body.error ? body : { ...body, ...traceFields(requestTrace) })) as typeof res.json;

  const hasAttachedImage = !!attachedImage?.base64;
  // False both when nothing is attached and when the id is stale (e.g. the
  // server restarted since the frontend last uploaded a document) — either
  // way, there's no in-memory chunk/embedding state to answer from.
  const hasActiveDocument = !!currentDocumentId && documentStore.has(currentDocumentId);

  if (!message) {
    return res.status(400).json({ error: "Message is required." });
  }

  if (requestInFlight) {
    // Mid-3D-model or picture: say how it's going rather than just "wait".
    // Not added to the conversation — the job's own turn is still open.
    if (runningJob) return res.json({ response: jobStatusReply(runningJob), hasProposedChanges: false });
    return res.status(429).json({ error: "Still processing the previous message — please wait." });
  }
  requestInFlight = true;
  runningJob = null;

  const endSessionPattern = /^(end session|new session|clear session|archive session)\.?$/i;
  if (endSessionPattern.test(message.trim())) {
    const archivePath = archiveSession("manual");
    requestInFlight = false;
    return res.json({
      response: archivePath
        ? "Session archived. Starting fresh."
        : "Nothing to archive — this session is already empty.",
      hasProposedChanges: false
    });
  }

  // Admin PIN commands ("unlock 1234", "set admin pin 1234", "admin lock").
  // Answered here, before the message is logged, kept in the history or
  // shown to any model.
  const adminCommand = parseAdminCommand(message);
  if (adminCommand) {
    const reply = await runAdminCommand(adminCommand, channel, channel !== "telegram" && wasSpokenAloud(message));
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false });
  }

  // Print confirm/cancel gets checked before anything else in the cascade
  // — a bare "print" or "yes" must win over every other intent (recall,
  // search, modification, etc.), the same way endSessionPattern above
  // short-circuits first. Only active while a slice is actually pending.
  const PRINT_CONFIRM_PATTERN = /^\s*(print(?:\s+it)?|yes,?\s*print(?:\s+it)?|go ahead(?:\s+and\s+print)?|start(?:\s+the)?\s+print)\s*[.!]?\s*$/i;
  const PRINT_CANCEL_PATTERN = /^\s*(no|cancel|nevermind|never\s*mind|skip|don'?t print)\s*[.!]?\s*$/i;
  if (pendingPrintJob) {
    if (Date.now() - pendingPrintJob.createdAt > PENDING_PRINT_EXPIRY_MS) {
      pendingPrintJob = null;
    } else if (PRINT_CONFIRM_PATTERN.test(message.trim()) && !(pendingPrintJob.modelId && openModelId && pendingPrintJob.modelId !== openModelId)) {
      // (A different model being open means "print it" is about that one, not
      // the slice waiting for another — it falls through and gets its own.)
      const job = pendingPrintJob;
      pendingPrintJob = null;
      requestInFlight = false;
      conversationHistory.push(`User: ${message}`);
      if (!isBambuConnectInstalled()) {
        const reply = "Bambu Connect doesn't seem to be installed — install it and sign into your Bambu account first (see PRINTER_SETUP.md), then try again.";
        conversationHistory.push(`Assistant: ${reply}`);
        saveHistory();
        return res.json({ response: reply, hasProposedChanges: false });
      }
      const launchResult = launchBambuConnect(job.gcodePath, job.subject);
      const reply = launchResult.success
        ? `Handed "${job.subject}" off to Bambu Connect — check its window to confirm and start the print.`
        : `Couldn't hand the file off to Bambu Connect: ${launchResult.error}`;
      conversationHistory.push(`Assistant: ${reply}`);
      saveHistory();
      return res.json({ response: reply, hasProposedChanges: false });
    } else if (PRINT_CANCEL_PATTERN.test(message.trim())) {
      try { fs.unlinkSync(pendingPrintJob.gcodePath); } catch { /* already gone or never existed */ }
      pendingPrintJob = null;
      requestInFlight = false;
      conversationHistory.push(`User: ${message}`);
      const reply = "Cancelled — the print job wasn't started.";
      conversationHistory.push(`Assistant: ${reply}`);
      saveHistory();
      return res.json({ response: reply, hasProposedChanges: false });
    }
    // Anything else falls through to normal routing below — a pending
    // print survives unrelated small talk rather than being force-consumed.
  }

  // A model the user brought in and has open in the viewer: sizing, cutting,
  // repairing, undo, "edit it or make a copy?". Answered here, before intent
  // classification, because it only fires when such a model is open and the
  // wording is specific (see modelEdit.ts).
  const picked = readSelection(pickedPart);
  const modelTurn = await handleModelTurn(message, openModelId, picked);
  if (modelTurn) {
    requestInFlight = false;
    conversationHistory.push(`User${channelTag}: ${message}`);
    conversationHistory.push(`Assistant: ${modelTurn.response}`);
    saveHistory();
    const { response, ...rest } = modelTurn;
    return res.json({ response, hasProposedChanges: false, ...rest });
  }

  // --- Who just spoke? ---
  const voiceClip = channel === "telegram" ? null : takeVoiceClip(message);
  let adminVerdict: ReturnType<typeof adminCheck> | null = null;
  const getAdmin = () => (adminVerdict ??= adminCheck(channel, voiceClip));
  const voiceStep = (reply: string) => {
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false });
  };

  // "Learn my voice" in progress: each recording goes to that person's voice
  // until there's enough. Not added to the conversation — it's whatever they
  // chose to read out.
  if (pendingVoiceEnrollment) {
    const enrol = pendingVoiceEnrollment;
    const fresh = Date.now() - enrol.createdAt <= VOICE_ENROLL_EXPIRY_MS;
    const stop = /^\s*(cancel|stop|never ?mind|forget it|skip|that'?s (enough|all))\b/i.test(message);
    const disputed = /\bi (?:wasn'?t|was not|didn'?t|did not) (?:ask|asking)\b|\bthat'?s not what i (?:meant|said|asked)\b/i.test(message);
    if (!fresh || !voiceClip || stop || disputed) {
      pendingVoiceEnrollment = null;
      if (fresh && stop) {
        return voiceStep(enrol.samples > 0
          ? `Okay, I'll stop there. I've kept what I heard of ${enrol.name}'s voice (about ${Math.round(enrol.seconds)} seconds).`
          : `Okay — I won't learn ${enrol.name}'s voice after all.`);
      }
    } else {
      try {
        const r = await speechFetch("/voiceprints/learn", jsonPost({ clip_id: voiceClip.clipId, name: enrol.name, source: "enrol" }));
        if (!r.ok) throw new Error(typeof r.data?.detail === "string" ? r.data.detail : `HTTP ${r.status}`);
        if (!r.data.learned) {
          const reason: string = r.data.reason ?? "";
          if (reason.startsWith("sounds like")) {
            return voiceStep(`That sounded just like ${r.data.sounds_like}, who I already know, so I didn't use it. Is that really ${enrol.name}? Keep going if so, or say "stop".`);
          }
          return voiceStep(reason === "too short"
            ? "That was a bit short — say a little more."
            : `I couldn't use that one (${reason || "unknown reason"}). Keep going.`);
        }
        enrol.samples++;
        enrol.seconds += voiceClip.seconds;
        if (enrol.seconds < VOICE_ENROLL_TARGET_SECONDS) {
          return voiceStep(`Got it — about ${Math.round(enrol.seconds)} of ${VOICE_ENROLL_TARGET_SECONDS} seconds so far. Keep going.`);
        }
        pendingVoiceEnrollment = null;
        console.log(`[voice] Taught ${enrol.name}'s voice: ${enrol.samples} clips, ${enrol.seconds.toFixed(0)}s`);
        return voiceStep(`That's enough — I'll recognise ${ownerName()?.toLowerCase() === enrol.name.toLowerCase() ? "your" : `${enrol.name}'s`} voice from now on.` +
          (isVisionEnabled() ? " And whenever the camera can see just you while you talk to me, I'll keep learning it, so I should get better at it." : ""));
      } catch (err: any) {
        pendingVoiceEnrollment = null;
        return voiceStep(`I couldn't learn that: ${err.message}`);
      }
    }
  }
  if (voiceClip) void learnVoiceFromCamera(voiceClip);

  // Answer to "want me to remember that ...?" (see suggestMemoryFact).
  // Unlike a pending print, anything other than a clear yes/no drops the
  // suggestion — moving on to something else is taken as "no".
  const MEMORY_YES_PATTERN = /^\s*(y(es|eah|ep|up)?|sure( thing)?|ok(ay)?|please( do)?|yes,? please|go (for it|ahead)|do it|remember (it|that)|definitely|of course|absolutely)\s*[.!]*\s*$/i;
  const MEMORY_NO_PATTERN = /^\s*(no|nope|nah|no,? thanks?( you)?|don'?t|please don'?t|no need|forget (it|that)|skip( it)?|not really)\s*[.!]*\s*$/i;
  if (pendingMemorySuggestion) {
    const suggestion = pendingMemorySuggestion;
    pendingMemorySuggestion = null;
    const fresh = Date.now() - suggestion.createdAt <= PENDING_MEMORY_EXPIRY_MS;
    const isYes = fresh && MEMORY_YES_PATTERN.test(message);
    const isNo = fresh && MEMORY_NO_PATTERN.test(message);

    if (isYes || isNo) {
      let reply: string;
      if (isYes) {
        reply = saveMemoryFact(suggestion.key, suggestion.value)
          ? `Got it — I'll remember that ${suggestion.phrase}.`
          : "I can't save that right now — there's a drafted memory change waiting for your approval. Approve or discard it, then tell me again.";
        console.log(`[memory] Saved picked-up fact ${suggestion.key} = ${JSON.stringify(suggestion.value)}`);
      } else {
        declinedMemorySuggestions.add(`${suggestion.key}=${String(suggestion.value).toLowerCase()}`);
        reply = "No problem, I won't remember that.";
      }
      conversationHistory.push(`User${channelTag}: ${message}`);
      conversationHistory.push(`Assistant${channelTag}: ${reply}`);
      saveHistory();
      requestInFlight = false;
      return res.json({ response: reply, hasProposedChanges: false });
    }
  }

  // "Yes" to Noah's own offer to benchmark models (see BENCHMARK_OFFER_PATTERN).
  if (pendingBenchmarkOffer) {
    const offer = pendingBenchmarkOffer;
    pendingBenchmarkOffer = null;
    if (Date.now() - offer.createdAt <= PENDING_MEMORY_EXPIRY_MS && MEMORY_YES_PATTERN.test(message)) {
      conversationHistory.push(`User${channelTag}: ${message}`);
      try {
        const reply = await runSpeedBenchmark(offer.models);
        conversationHistory.push(`Assistant${channelTag}: ${reply}`);
        saveHistory();
        return res.json({ response: reply, hasProposedChanges: false });
      } catch (err: any) {
        return res.status(500).json({ error: err.message });
      } finally {
        requestInFlight = false;
      }
    }
  }

  // "Yes" to Noah's offer to make a picture or 3D model: carry on exactly as
  // if the user had asked for it in so many words, so the real pipeline runs.
  if (pendingGenerationOffer) {
    const offer = pendingGenerationOffer;
    pendingGenerationOffer = null;
    if (Date.now() - offer.createdAt <= PENDING_MEMORY_EXPIRY_MS && MEMORY_YES_PATTERN.test(message) && !hasAttachedImage) {
      console.log(`[offer] "${message}" accepts Noah's offer — running: ${offer.request}`);
      message = offer.request;
    }
  }

  // --- Email, read only (see mail.ts) ---
  // Decided from the user's own words, before any model sees the message. The reply goes to the screen only:
  // the history keeps a marker instead, so nothing from an email reaches memory, recall, Telegram or a later
  // turn where Noah could act on it.
  const lastLine = conversationHistory[conversationHistory.length - 1] ?? "";
  const mailRequest = hasAttachedImage ? null : parseMailRequest(message, { hasList: lastLine === `Assistant: ${MAIL_LIST_MARK}`, hasOpen: lastLine === `Assistant: ${MAIL_OPEN_MARK}` });
  if (mailRequest) {
    setTraceIntent("EMAIL");
    const mailReply = (reply: string, kept: string) => {
      conversationHistory.push(`User${channelTag}: ${message}`);
      conversationHistory.push(`Assistant${channelTag}: ${kept}`);
      saveHistory();
      requestInFlight = false;
      return res.json({ response: reply, hasProposedChanges: false });
    };
    const say = (reply: string) => mailReply(reply, reply);
    if (channel === "telegram") return say("I only read email out on the PC.");
    if (!noahSettings.emailEnabled) return say("Email reading is off. Turn it on in Settings, under Email.");
    if (!(await getAdmin()).admin) return say(adminDeniedReply("Your email"));
    try {
      const reply = await mailDesk.answer(mailRequest);
      console.log(`[mail] ${mailRequest.kind}`);      // never the contents
      const opened = mailRequest.kind === "open" || mailRequest.kind === "ask";
      return mailReply(reply, mailRequest.kind === "readonly" ? reply : opened ? MAIL_OPEN_MARK : MAIL_LIST_MARK);
    } catch (err: any) {
      console.log(`[mail] failed: ${err.code ?? err.name}`);
      return say("I couldn't read your email just now. Thunderbird may be rewriting the file; try again in a moment.");
    }
  }

  // --- What is this message about? ---
  // noah:4b names it (see intentPrompt) instead of keyword lists, which
  // missed any phrasing nobody had thought of ("who do you see?" never
  // reached the camera). 85/88 on distill/intentcheck.ts vs 67/88 for the
  // keywords, ~0.2 s. Look-ups go by this alone (intentSays); actions that
  // change something still need their keywords and this only confirms them
  // (intentAllows), since a wrong guess there acts — turns the camera on,
  // starts a long 3D job. If the check fails, the keywords decide as before.
  const previousReplyTail = [...conversationHistory].reverse().find(h => h.startsWith("Assistant"))?.replace(/^Assistant[^:]*:\s*/, "").slice(-400);
  let intent: Intent | null = null;
  try {
    // 30s: pays the chat model's reload if it was unloaded after idling,
    // which the reply would need anyway.
    const raw = await withPurpose("deciding what you meant", () => callOllamaModel(intentPrompt({ message, tools: getMcpToolSummary(), previousReply: previousReplyTail, hasImage: hasAttachedImage, lessons: lessons.relevant(message).map(lessonLine) }), 5, CHAT_MODEL, 30000, 0));
    intent = parseIntent(raw);
    setTraceIntent(intent);
    console.log(`[intent] ${intent ?? `unclear ("${raw.trim()}") — using keywords`}`);
  } catch (err: any) {
    console.log(`[intent] check failed (${err.message}) — using keywords`);
  }
  const intentSays = (label: Intent, keywordsSay: boolean) => intent ? intent === label : keywordsSay;
  // BIG is "needs care/tools", not a different subject, so it doesn't veto.
  const intentAllows = (labels: Intent[], keywordsSay: boolean) => keywordsSay && (!intent || intent === "BIG" || labels.includes(intent));

  // --- Corrections: "no, that's not what I meant" teaches the labeller ---
  const lessonReply = (reply: string) => {
    conversationHistory.push(`User${channelTag}: ${message}`);
    conversationHistory.push(`Assistant${channelTag}: ${reply}`);
    saveHistory();
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false });
  };
  // "How is the search coming along?" A search is done before Noah replies, so none is ever in
  // progress. The labeller called this a question about his services ("Search is online and
  // ready"), so it is answered here instead.
  if (isSearchProgressQuestion(message) && !hasAttachedImage) {
    console.log("[search] A question about a search in progress — nothing is running, saying so.");
    return lessonReply(searchProgressReply(lastAssistantLine(conversationHistory)));
  }
  // Only ever the message said just before this one: some are answered without
  // being labelled, and a lesson about an older one would be wrong.
  const lastSaid = [...conversationHistory].reverse().find(h => h.startsWith("User"))?.replace(/^User[^:]*:\s*/, "");
  const earlierTurn = lastIntentTurn && lastIntentTurn.message === lastSaid ? lastIntentTurn : null;
  if (intent && intent !== "CORRECTION") lastIntentTurn = { message, intent, at: Date.now() };
  if (intent === "CORRECTION") {
    // Only the owner can teach him, and only about the message just before.
    // Anyone else is told it wasn't saved: left to the chat model, it copied
    // the owner's "got it" reply from earlier and claimed to have learned.
    let taught: string | null = null;
    if (earlierTurn && Date.now() - earlierTurn.at <= LESSON_WINDOW_MS && !hasAttachedImage) {
      try {
        // The label over-calls this, so ask once more, plainly, before saving anything.
        const verdict = await callOllamaModel(correctionCheckPrompt({ earlier: earlierTurn.message, reply: previousReplyTail, message }), 3, CHAT_MODEL, 30000, 0);
        if (!/^\W*yes\b/i.test(verdict)) throw new Error("not a complaint: " + verdict.trim());
        if (!(await getAdmin()).admin) {
          console.log("[lessons] not saved: the correction didn't come from the owner");
          return lessonReply("Sorry about that. I only learn from the owner's corrections, so I haven't saved this one. Tell me what you meant and I'll do that now.");
        }
        const raw = await callOllamaModel(lessonPrompt({ earlier: earlierTurn.message, label: earlierTurn.intent, reply: previousReplyTail, correction: message }), 5, CHAT_MODEL, 30000, 0);
        const right = parseIntent(raw);
        if (right && right !== "CORRECTION" && right !== earlierTurn.intent) {
          const how = lessons.add({ message: earlierTurn.message, wrong: earlierTurn.intent, right });
          console.log(`[lessons] ${how}: ${JSON.stringify(shortened(earlierTurn.message, 100))} ${earlierTurn.intent} -> ${right}`);
          // Whatever the wrong guess started, stop it.
          const stopped: string[] = [];
          if (earlierTurn.intent === "VOICES" || earlierTurn.intent === "FACES") {
            if (pendingVoiceEnrollment) { pendingVoiceEnrollment = null; stopped.push("the voice lesson"); }
            if (pendingVoiceForget) { pendingVoiceForget = null; stopped.push("the voice forget question"); }
            if (pendingFaceConfirm) { pendingFaceConfirm = null; stopped.push("the face question"); }
          }
          taught = `Got it, sorry. When you say something like ${JSON.stringify(shortened(earlierTurn.message))}, I'll treat it as ${phraseFor(right)}, not ${phraseFor(earlierTurn.intent)}.` +
            (stopped.length ? ` I've also dropped ${stopped.join(" and ")}.` : "") + ` (Say "forget that lesson" if I've got it wrong.)`;
        } else {
          console.log(`[lessons] no lesson from that: the model said ${right ?? `?${raw.trim()}`} (it had been ${earlierTurn.intent})`);
        }
      } catch (err: any) {
        console.log(`[lessons] no lesson (${err.message})`);
      }
    }
    if (taught) return lessonReply(taught);
    // Nothing to learn from it ("no, I meant Belfast" is a detail of the same
    // request): sort it again without that label, so a follow-up still works.
    try {
      const raw = await withPurpose("deciding what you meant", () => callOllamaModel(intentPrompt({ message, tools: getMcpToolSummary(), previousReply: previousReplyTail, hasImage: hasAttachedImage, lessons: lessons.relevant(message).map(lessonLine), noCorrection: true }), 5, CHAT_MODEL, 30000, 0));
      intent = parseIntent(raw) ?? "CHAT";
      setTraceIntent(intent);
    } catch {
      intent = "CHAT";
    }
    console.log(`[intent] ${intent} (not taken as a correction)`);
    lastIntentTurn = { message, intent, at: Date.now() };
  }

  // "What have you learned from my corrections?" / "forget that lesson"
  const lessonForget = lessonToForget(message);
  const LESSON_LABELS: Intent[] = ["MEMORY", "RECALL", "SETTINGS", "CHAT"];
  if (intentAllows(LESSON_LABELS, lessonForget !== null || LESSON_LIST_PATTERN.test(message)) && !hasAttachedImage) {
    if (!(await getAdmin()).admin) return lessonReply(adminDeniedReply("What I've learned from corrections"));
    const all = lessons.all();
    if (lessonForget !== null) {
      if (lessonForget === "all") {
        const n = lessons.forgetAll();
        return lessonReply(n > 0 ? `Done, I've forgotten all ${n} correction${n === 1 ? "" : "s"}.` : "I haven't learned anything from corrections yet.");
      }
      const gone = lessonForget === "last" ? lessons.forgetLast() : lessons.forgetNumber(lessonForget);
      return lessonReply(gone
        ? `Okay, I've forgotten that one (${JSON.stringify(shortened(gone.message, 60))} as ${phraseFor(gone.right)}).`
        : all.length === 0 ? "I haven't learned anything from corrections yet." : `I don't have a correction number ${lessonForget}; I have ${all.length}.`);
    }
    return lessonReply(all.length === 0
      ? "I haven't learned anything from corrections yet. If I read a message wrong, tell me (\"that's not what I meant\") and I'll remember."
      : `I've learned ${all.length} correction${all.length === 1 ? "" : "s"}:\n` +
        all.slice(-10).map((l, i) => `${all.length - Math.min(10, all.length) + i + 1}. ${JSON.stringify(shortened(l.message, 70))} is ${phraseFor(l.right)}, not ${phraseFor(l.wrong)}`).join("\n") +
        `\nSay "forget that lesson" (the last one), "forget lesson 2" or "forget all my corrections" to undo.`);
  }

  // --- Voices: teach, forget, list, "who's speaking?" ---
  // Like faces: keywords find a request that changes something and the 4B
  // confirms it (it files "learn my voice" under VOICES, SETTINGS or MEMORY
  // depending on the day); questions go by the 4B alone.
  const voiceReply = (reply: string) => {
    conversationHistory.push(`User${channelTag}: ${message}`);
    conversationHistory.push(`Assistant${channelTag}: ${reply}`);
    saveHistory();
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false });
  };
  // --- This PC: volume, mute and brightness happen straight away; lock and sleep are asked about first ---
  const systemReply = (reply: string) => {
    conversationHistory.push(`User${channelTag}: ${message}`);
    conversationHistory.push(`Assistant${channelTag}: ${reply}`);
    saveHistory();
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false });
  };
  if (pendingSystemConfirm) {
    const pending = pendingSystemConfirm;
    pendingSystemConfirm = null;
    if (Date.now() - pending.createdAt <= SYSTEM_CONFIRM_MS) {
      if (MEMORY_YES_PATTERN.test(message)) { console.log(`[system] Confirmed: ${pending.cmd.kind}`); return systemReply(await runSystemCommand(pending.cmd)); }
      if (MEMORY_NO_PATTERN.test(message)) return systemReply("Okay, I won't.");
    }
  }
  // The 4B has no label for these (it files real orders under CHAT, and "what's the volume right now?" under SONG
  // or STATUS), so the strict keyword reader decides: it needs an order about volume, brightness, mute, lock or
  // sleep, and ignores code and how-to questions. Only labels for a clearly different job (camera, picture, 3D,
  // web search, research...) keep a message away from it.
  const SYSTEM_OK_LABELS: Intent[] = ["CHAT", "BIG", "SETTINGS", "SONG", "STATUS", "HARDWARE"];
  const systemCommand = !hasAttachedImage && (!intent || SYSTEM_OK_LABELS.includes(intent)) ? parseSystemCommand(message) : null;
  if (systemCommand) {
    if (needsConfirm(systemCommand)) {
      pendingSystemConfirm = { cmd: systemCommand, createdAt: Date.now() };
      return systemReply(confirmQuestion(systemCommand));
    }
    console.log(`[system] ${JSON.stringify(systemCommand)}`);
    return systemReply(await runSystemCommand(systemCommand));
  }
  const VOICE_ACTION_LABELS: Intent[] = ["VOICES", "FACES", "CAMERA", "MEMORY", "SETTINGS", "CHAT"];
  const voiceTeachTarget = intentAllows(VOICE_ACTION_LABELS, voiceToTeach(message) !== null) ? voiceToTeach(message) : null;
  const voiceForgetTarget = intentAllows(VOICE_ACTION_LABELS, voiceToForget(message) !== null) ? voiceToForget(message) : null;
  const voiceQuestion = !voiceTeachTarget && !voiceForgetTarget && !hasAttachedImage && (VOICE_QUESTION_PATTERN.test(message) || !notAskingForAList(message))
    && (intent ? intent === "VOICES" : VOICE_QUESTION_PATTERN.test(message));
  const voiceOwnerOrName = (target: string) => (ownerName()?.toLowerCase() === target.toLowerCase() ? "your" : `${target}'s`);

  if (pendingVoiceForget) {
    const pending = pendingVoiceForget;
    pendingVoiceForget = null;
    const fresh = Date.now() - pending.createdAt <= PENDING_MEMORY_EXPIRY_MS;
    if (fresh && MEMORY_YES_PATTERN.test(message)) {
      try {
        const r = await speechFetch(`/voiceprints/${encodeURIComponent(pending.name)}`, { method: "DELETE" });
        return voiceReply(r.data?.forgotten ? `Done — I've forgotten ${voiceOwnerOrName(pending.name)} voice.` : `I don't have a saved voice for ${pending.name} any more.`);
      } catch {
        return voiceReply("I couldn't reach the speech service to do that.");
      }
    }
    if (fresh && MEMORY_NO_PATTERN.test(message)) return voiceReply(`Okay, I'll keep ${voiceOwnerOrName(pending.name)} voice.`);
  }

  if (voiceTeachTarget || voiceForgetTarget || voiceQuestion) {
    const voices = await knownVoices();
    if (!voices) return voiceReply("I can't reach the speech service, so I can't do anything with voices right now.");
    if (!voices.available) {
      return voiceReply("Voice recognition isn't set up yet — the speaker model hasn't been downloaded. SPEECH_SETUP.md has the one command that does it.");
    }
    const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

    if (voiceTeachTarget) {
      if (channel === "telegram") return voiceReply("Voices are learned through the microphone on the PC — ask me there.");
      if (voiceTeachTarget !== SELF && !(await getAdmin()).admin) return voiceReply(adminDeniedReply("Teaching me someone else's voice"));
      const name = voiceTeachTarget === SELF ? await resolveSpeaker(message, voiceClip?.speaker.name ?? null) : voiceTeachTarget;
      if (name.startsWith("?")) {
        return voiceReply(`I'm not sure who you are. Say "learn Sam's voice" with the name, or tell me your name first.`);
      }
      const existing = voices.people.find(p => p.name.toLowerCase() === name.toLowerCase());
      pendingVoiceEnrollment = { name: existing?.name ?? name, seconds: 0, samples: 0, createdAt: Date.now() };
      return voiceReply(`Okay — hold the mic button and talk to me for about ${VOICE_ENROLL_TARGET_SECONDS} seconds${voiceTeachTarget === SELF ? "" : `, as ${name}`}, and I'll learn ${voiceOwnerOrName(name)} voice. ` +
        `Anything works: read something out, tell me about your day. A few sentences at a time is best. I'll say when I've got enough.` +
        (existing ? ` (I already have ${plural(existing.samples, "sample")} of ${voiceOwnerOrName(name)} voice; this adds to them.)` : ""));
    }

    if (voiceForgetTarget) {
      if (voiceForgetTarget !== SELF && !(await getAdmin()).admin) return voiceReply(adminDeniedReply("Forgetting someone else's voice"));
      const name = voiceForgetTarget === SELF ? await resolveSpeaker(message, voiceClip?.speaker.name ?? null) : voiceForgetTarget;
      const match = voices.people.find(p => p.name.toLowerCase() === name.toLowerCase());
      if (!match) return voiceReply(name.startsWith("?") ? "I'm not sure whose voice you mean." : `I don't have a saved voice for ${name}.`);
      pendingVoiceForget = { name: match.name, createdAt: Date.now() };
      return voiceReply(`Forget ${voiceOwnerOrName(match.name)} voice? That deletes all ${plural(match.samples, "sample")} and can't be undone.`);
    }

    // A question. Names only for the admin (the room may be full of people);
    // everyone else gets counts.
    const admin = (await getAdmin()).admin;
    const taughtTotal = voices.people.reduce((n, p) => n + p.taught, 0);
    const learnedTotal = voices.people.reduce((n, p) => n + p.learned, 0);
    const parts = [taughtTotal > 0 ? `${plural(taughtTotal, "sample")} taught` : "", learnedTotal > 0 ? `${learnedTotal} learned from the camera` : ""].filter(Boolean);
    const named = voices.people.map(p => `${p.name} (${p.taught > 0 ? `${plural(p.taught, "sample")} taught` : ""}${p.taught > 0 && p.learned > 0 ? ", " : ""}${p.learned > 0 ? `${p.learned} learned from the camera` : ""})`);
    const namedText = named.length <= 1 ? named[0] ?? "" : `${named.slice(0, -1).join(", ")} and ${named[named.length - 1]}`;
    const known = voices.people.length === 0
      ? `I don't know anyone's voice yet. Say "learn my voice" and talk to me for about ${VOICE_ENROLL_TARGET_SECONDS} seconds.`
      : admin
        ? `I know ${plural(voices.people.length, "voice")}: ${namedText}.`
        : `I know ${plural(voices.people.length, "voice")}${parts.length ? ` (${parts.join(", ")})` : ""}. I only say whose to the owner.`;
    if (voiceClip && voices.people.length > 0) {
      const sp = voiceClip.speaker;
      const heard = !admin
        ? (sp.name ? "I recognise that voice." : "I don't recognise that voice.")
        : sp.name
          ? `That sounded like ${sp.name}.`
          : sp.best ? `I don't recognise that voice. The closest I know is ${sp.best}, but not close enough to say.` : "I don't recognise that voice.";
      return voiceReply(`${heard} ${known}`);
    }
    if (!voiceClip && voices.people.length > 0 && /\b(my|me|speaking|talking|this)\b/i.test(message)) {
      return voiceReply(`I can only tell by ear when you speak to me with the mic. ${known}`);
    }
    return voiceReply(known + (isVisionEnabled() ? "" : " (The camera's off, so I'm not picking up new ones on my own.)"));
  }

  // --- Faces: enrol, name, list, forget ---
  // Answered before anything else reads the message: "remember this face",
  // "forget Sarah's face" and "that's Sarah" would otherwise be taken as
  // memory edits or plain chat.
  //
  // Photo enrolment ("remember this face as Noel" + an attached photo).
  // Deliberately loose on the trigger (just "remember [this/that/him/her/
  // them] ... face/person" somewhere nearby) — the actual name is pulled out
  // separately by extractEnrollName, which tries several natural phrasings
  // ("as X", "name is X", "this is X", "called X"). Confirmed live:
  // requiring the name to immediately follow "as" missed "remember this
  // face, name is Joshua" entirely. "Remember Sarah's face" / "add more
  // samples of me" with a photo attached enrols from the photo too.
  const ENROLL_FACE_TRIGGER_PATTERN = /\bremember (?:this|that|him|her|them)\b[\s\S]{0,20}\b(?:face|person)\b/i;
  // "my face" / "me" means whoever is talking (see resolveSpeaker); on
  // Telegram that's always the owner (the bot only answers the owner).
  // Keywords find the request; the 4B confirms it's about faces (it vetoes
  // "scan my face for the 3D printer" and the like).
  const keywordLiveTarget = liveEnrollTarget(message);
  const rawLiveTarget = intentAllows(["FACES", "CAMERA"], keywordLiveTarget !== null) ? keywordLiveTarget : null;
  const liveTarget = rawLiveTarget === SELF
    ? (channel === "telegram" ? ownerName() ?? "?" : await resolveSpeaker(message, voiceClip?.speaker.name ?? null))
    : rawLiveTarget;
  const faceEnrollName = hasAttachedImage
    ? (intentAllows(["FACES", "CAMERA", "MEMORY", "IMAGE"], ENROLL_FACE_TRIGGER_PATTERN.test(message)) ? extractEnrollName(message) : null) ?? (liveTarget && !liveTarget.startsWith("?") ? liveTarget : null)
    : null;
  const looksLikeFaceEnrollRequest = faceEnrollName !== null;
  console.log("LOOKS LIKE FACE ENROLL REQUEST:", looksLikeFaceEnrollRequest, "| name:", faceEnrollName, "| live:", liveTarget);

  const faceReply = (reply: string, extra: Record<string, unknown> = {}) => {
    conversationHistory.push(`User${channelTag}: ${message}`);
    conversationHistory.push(`Assistant${channelTag}: ${reply}`);
    saveHistory();
    requestInFlight = false;
    return res.json({ response: reply, hasProposedChanges: false, ...extra });
  };
  const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const isOwner = (name: string) => ownerName()?.toLowerCase() === name.toLowerCase();
  // Anyone may add to their own face; naming anyone else, or taking the
  // owner's name, is admin-only.
  const mayEnrol = async (name: string) =>
    (await getAdmin()).admin ||
    (!isOwner(name) && (await resolveSpeaker(message, voiceClip?.speaker.name ?? null)).toLowerCase() === name.toLowerCase());

  try {
    // "Yes" to "save it anyway?" / "forget X's face?"
    if (pendingFaceConfirm) {
      const pending = pendingFaceConfirm;
      pendingFaceConfirm = null;
      const fresh = Date.now() - pending.createdAt <= PENDING_MEMORY_EXPIRY_MS;
      const isYes = fresh && MEMORY_YES_PATTERN.test(message);
      const isNo = fresh && MEMORY_NO_PATTERN.test(message);
      if (pending.kind === "live") {
        // "Save it as Joshua?" — yes = the lookalike; "no, it's Noel" /
        // "save it as Noel" = that name; a plain no = don't save.
        const named = fresh ? message.match(/\b(?:it'?s|it is|this is|that'?s|i'?m|i am|as)\s+([A-Za-z][a-z-]+)\b(?!')/i) : null;
        const namedAs = named && !NOT_A_PERSON.test(named[1]) ? resolveKnownName(named[1]) : null;
        const saveAs = namedAs ?? (isYes ? pending.lookalike ?? pending.name : null);
        if (saveAs || isNo) {
          const r = await visionFetch("/enroll/live/confirm", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ save: !!saveAs, name: saveAs }) });
          if (r.ok) recordedLiveEnrollments.add(r.data.id);
          return faceReply(r.ok ? r.data.message : visionError(r.data, "That face scan has already finished."), { faceScan: { ended: true } });
        }
      }
      if (isNo) {
        return faceReply(pending.kind === "forget" ? `Okay, I'll keep ${pending.name}'s face.` : "Okay — I didn't save it.");
      }
      if (isYes && pending.kind === "forget") {
        const removed = await forgetFace(pending.name);
        return faceReply(removed ? `Done — I've forgotten ${pending.name}'s face.` : `I don't have a saved face for ${pending.name} any more.`);
      }
      if (isYes && pending.kind === "photo") {
        const r = await visionFetch("/enroll", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: pending.name, base64: pending.base64, mimeType: pending.mimeType, force: true }) }, 10000);
        return faceReply(r.ok ? `Saved — that's ${plural(r.data.samples, "sample")} of ${r.data.name}'s face now.` : `Couldn't save that face: ${visionError(r.data, "unknown error")}`);
      }
      if (isYes && pending.kind === "recent") {
        const r = await visionFetch("/enroll/recent", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: pending.name, force: true }) });
        return faceReply(r.ok ? `Saved — I'll recognise ${r.data.name} from now on.` : visionError(r.data, "Couldn't save that face."));
      }
    }

    const keywordForget = faceToForget(message);
    const rawForget = intentAllows(["FACES", "CAMERA", "MEMORY"], keywordForget !== null) ? keywordForget : null;

    // "That's Sarah" right after "Someone I don't recognize just showed up."
    const lastAssistant = [...conversationHistory].reverse().find(line => line.startsWith("Assistant"));
    const strangerCandidate = !hasAttachedImage && channel !== "telegram" && message.trim().split(/\s+/).length <= 10
      && lastAssistant?.includes("Someone I don't recognize just showed up.") ? strangerName(message) : null;
    const stranger = intentAllows(["FACES", "CAMERA", "CHAT"], strangerCandidate !== null) ? strangerCandidate : null;

    // "Who do you know?" — or anything the 4B files under faces that isn't
    // one of the actions below ("can you learn what my girlfriend looks
    // like?" gets the list plus how to add someone).
    const facesQuestion = intent
      ? intent === "FACES" && !rawLiveTarget && !rawForget && !looksLikeFaceEnrollRequest && !stranger && (FACE_LIST_PATTERN.test(message) || !notAskingForAList(message))
      : FACE_LIST_PATTERN.test(message);
    if (facesQuestion) {
      const faces = enrolledFaces();
      if (faces.length === 0) {
        return faceReply(`I don't know anyone's face yet. Say "scan my face" and I'll learn yours with the camera.`);
      }
      if (!(await getAdmin()).admin) return faceReply(`I know ${plural(faces.length, "face")}. I only say whose to the owner.`);
      const list = faces.map(f => `${f.name} (${plural(f.samples, "sample")})`);
      const listText = list.length === 1 ? list[0] : `${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`;
      let reply = `I know ${plural(faces.length, "face")}: ${listText}.`;
      const thin = faces.filter(f => f.samples < 5);
      if (thin.length > 0) {
        const f = thin[0];
        reply += isOwner(f.name)
          ? ` You've only got ${plural(f.samples, "sample")} — say "scan my face" to add more and I'll recognise you more reliably.`
          : ` ${f.name} has only ${plural(f.samples, "sample")} — "scan ${f.name}'s face" would make recognising them more reliable.`;
      }
      if (!FACE_LIST_PATTERN.test(message)) reply += ` To teach me someone new, say "scan <their name>'s face" while they're in front of the camera.`;
      if (!isVisionEnabled()) reply += " (The camera's turned off right now, so I'm not recognising anyone.)";
      return faceReply(reply);
    }

    if (rawForget && rawForget !== SELF && !(await getAdmin()).admin) return faceReply(adminDeniedReply("Forgetting someone else's face"));
    const forgetName = rawForget === SELF
      ? (channel === "telegram" ? ownerName() ?? "?self" : await resolveSpeaker(message, voiceClip?.speaker.name ?? null))
      : rawForget;
    if (forgetName === "?self") return faceReply("I don't recognise your face, so there's nothing of yours to forget.");
    if (forgetName) {
      const match = enrolledFaces().find(f => f.name.toLowerCase() === forgetName.toLowerCase());
      if (!match) return faceReply(`I don't have a saved face for ${forgetName}.`);
      pendingFaceConfirm = { kind: "forget", name: match.name, createdAt: Date.now() };
      return faceReply(`Forget ${match.name}'s face? That deletes all ${plural(match.samples, "sample")} and can't be undone.`);
    }

    const pet = looksLikeFaceEnrollRequest || liveTarget ? petFaceRequest(message, faceEnrollName ?? liveTarget) : null;
    if (pet !== null) {
      return faceReply(`I can only learn people's faces — my face recognition doesn't work on animals, so I can't learn ${pet ? `${pet}'s` : "a pet's"} face, sorry.`);
    }

    if (looksLikeFaceEnrollRequest && !(await mayEnrol(faceEnrollName!))) return faceReply(adminDeniedReply("Teaching me someone else's face"));
    if (looksLikeFaceEnrollRequest) {
      const name = faceEnrollName!;
      const r = await visionFetch("/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, base64: attachedImage!.base64, mimeType: attachedImage!.mimeType })
        // Face detection is CPU-bound; under contention (the scan loop
        // mid-tick) it can run slow, and this holds requestInFlight.
      }, 10000);
      if (r.status === 409 && r.data?.detail?.conflict) {
        pendingFaceConfirm = { kind: "photo", name, base64: attachedImage!.base64, mimeType: attachedImage!.mimeType, createdAt: Date.now() };
        return faceReply(`That face looks a lot like ${r.data.detail.conflict.name}, who I already know. Save it as ${name} anyway?`);
      }
      if (!r.ok) return faceReply(`Couldn't learn that face: ${visionError(r.data, "unknown error")}`);
      if (r.data.duplicate) return faceReply(`I've already got that exact photo of ${r.data.name} — try a different one.`);
      return faceReply(`Got it — I'll remember ${r.data.name}'s face. That's ${plural(r.data.samples, "sample")} now.`);
    }

    if (liveTarget) {
      if (liveTarget === "?self") return faceReply(`I don't recognise you yet — who am I scanning? Say something like "I'm Sarah, scan my face".`);
      if (liveTarget === "?") return faceReply(`Whose face should I scan? Say something like "scan Sarah's face".`);
      if (!(await mayEnrol(liveTarget))) return faceReply(adminDeniedReply("Scanning someone else's face"));
      if (channel === "telegram") {
        return faceReply(`I can only scan a face with the camera at the PC. From here, send me a photo and say "remember this face as ${liveTarget}".`);
      }
      if (!isVisionEnabled()) return faceReply("The camera's turned off — switch it on in Settings first, then ask me again.");
      const r = await visionFetch("/enroll/live/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: liveTarget }) });
      if (!r.ok) return faceReply(visionError(r.data, "I couldn't start the face scan."));
      const ownFace = rawLiveTarget === SELF || isOwner(r.data.name);
      // Naming who it's for when that was worked out (not said outright), so
      // a wrong guess is obvious before the scan, not after.
      const reply = rawLiveTarget === SELF && !selfIntroName(message)
        ? `Okay, ${r.data.name} — fit your face inside the outline and follow my directions.`
        : `Okay — fit ${ownFace ? "your" : `${r.data.name}'s`} face inside the outline and follow my directions.`;
      return faceReply(reply, { faceScan: { started: true, name: r.data.name } });
    }

    if (stranger) {
      if (!(await getAdmin()).admin) return faceReply(adminDeniedReply("Naming a stranger's face"));
      const r = await visionFetch("/enroll/recent", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: stranger }) });
      if (r.status === 409 && r.data?.detail?.conflict) {
        pendingFaceConfirm = { kind: "recent", name: stranger, createdAt: Date.now() };
        return faceReply(`Hmm, they look a lot like ${r.data.detail.conflict.name}. Save them as ${stranger} anyway?`);
      }
      if (!r.ok) return faceReply(`${visionError(r.data, "I couldn't save that face.")} Say "scan ${stranger}'s face" to do it with the camera.`);
      if (r.data.samples > r.data.saved) return faceReply(`Ah, ${r.data.name} — I've added that to what I know of their face.`);
      return faceReply(`Nice to meet you, ${r.data.name} — I'll recognise you next time.` + (r.data.saved < 3 ? ` I only got a quick look, so "scan ${r.data.name}'s face" sometime would make it stick.` : ""));
    }
  } catch (err: any) {
    return faceReply(`I couldn't reach the vision service: ${err.message}. Is the camera turned on in Settings?`);
  }

  conversationHistory.push(`User${channelTag}: ${message}`);
  saveHistory();

  const personality = loadFile(PERSONALITY_FILE);
  const memory = loadMemory();

  // "make it bigger", "mirror it", "simplify it", "fill the holes" all
  // contain words (edit/change/update) that wantsModification's own regex
  // below would otherwise swallow, misrouting a mesh-edit request into the
  // self-modification (personality.txt/memory.json patch) flow — confirmed
  // directly. Computed first so wantsModification can exclude it, same
  // "gate against something with a broader net" pattern as
  // NEGATED_MODIFICATION_PATTERN just below.
  const MESH_SCALE_PATTERN = /\b(make it|scale it|resize it|scale the (model|mesh)|resize the (model|mesh))\s+(\d+(\.\d+)?\s*(x|times)|(a\s+)?(bit\s+)?(bigger|larger|smaller|(twice|half)( as (big|large))?)|by\s+\d+%)\b/i;
  const MESH_MIRROR_PATTERN = /\b(mirror|flip)\s+(it|the (model|mesh))\b/i;
  const MESH_SIMPLIFY_PATTERN = /\b(simplify|decimate|reduce the (poly|polygon|face)( ?count)?|lower the (poly|polygon|detail)( ?count| level)?|fewer (polygons|faces|triangles))\b.{0,20}\b(it|the (model|mesh))?\b/i;
  const MESH_FILL_HOLES_PATTERN = /\b(fill|patch|close)\s+(the\s+)?(holes?|gaps?)\b/i;
  const looksLikeMeshEditRequest = intentAllows(["3D"], (
    MESH_SCALE_PATTERN.test(message) ||
    MESH_MIRROR_PATTERN.test(message) ||
    MESH_SIMPLIFY_PATTERN.test(message) ||
    MESH_FILL_HOLES_PATTERN.test(message)
  ));
  console.log("LOOKS LIKE MESH EDIT REQUEST:", looksLikeMeshEditRequest);

  // "Edit this photo to look like a painting" contains "edit," which
  // wantsModification's own regex below would otherwise swallow, misrouting
  // image restyling into the self-modification flow — same collision, same
  // fix pattern as looksLikeMeshEditRequest/looksLikeFaceEnrollRequest
  // above. Gated on hasAttachedImage since there's nothing to restyle
  // without a photo, with its own 3D-vocabulary exclusion (rather than
  // referencing looksLikeFusionRequest, which doesn't exist as a variable
  // yet at this point in the file).
  const looksLikeImageEditRequest = hasAttachedImage && !looksLikeMeshEditRequest && !looksLikeFaceEnrollRequest && !IMAGE_EDIT_3D_EXCLUDE_PATTERN.test(message) && intentAllows(["IMAGE"], IMAGE_EDIT_TRIGGER_PATTERN.test(message));
  console.log("LOOKS LIKE IMAGE EDIT REQUEST:", looksLikeImageEditRequest);

  // Camera pictures, only ever when asked. "Take a picture" returns the
  // picture; any other CAMERA question that isn't about faces ("what am I
  // holding?", "is the window open?") is answered by the 9B looking at one.
  // "Who's there?" keeps the quick face-recognition answer further down.
  const wantsCameraSnapshot = !hasAttachedImage && !looksLikeFaceEnrollRequest && (
    intentAllows(["CAMERA"], SNAPSHOT_TRIGGER_PATTERN.test(message)) ||
    (intent === "IMAGE" && CAMERA_PICTURE_EXPLICIT_PATTERN.test(message))
  );
  const wantsCameraLook = !hasAttachedImage && !looksLikeFaceEnrollRequest && !wantsCameraSnapshot && (intent
    ? intent === "CAMERA" && !CAMERA_WHO_PATTERN.test(message)
    : CAMERA_LOOK_PATTERN.test(message));
  console.log("WANTS CAMERA SNAPSHOT:", wantsCameraSnapshot, "| CAMERA LOOK:", wantsCameraLook);

  // Model comparison ("compare qwen3.5:4b and qwen3.5:9b on: write a haiku").
  // Requires BOTH the word "compare"/"vs"/"versus" AND at least 2 colon-form
  // Ollama model identifiers (e.g. "qwen3.5:9b") — that combination is
  // distinctive enough (nothing else in this cascade produces or expects
  // colon-form tokens) that it's checked and branched on first, ahead of
  // every other early-return intent, rather than threaded through each of
  // their exclusion chains like looksLikeHardwareQuery/looksLikeModelRecommendQuery
  // below had to be. The leading-letter requirement is deliberate — confirmed
  // live that a plain "compare 10:30 and 11:45" false-positived on a naive
  // \w+:\w+ pattern (both look like colon-form tokens); every real Ollama
  // model name starts with a letter (qwen3.5, llama3.1, gemma4, ...), so this
  // excludes bare numeric/time-like tokens without excluding any real model.
  const MODEL_NAME_TOKEN_PATTERN = /\b[a-zA-Z][\w.-]*:[\w.-]+\b/g;
  const COMPARE_MODELS_TRIGGER_PATTERN = /\b(compare|vs\.?|versus)\b/i;
  const compareModelTokens = message.match(MODEL_NAME_TOKEN_PATTERN) ?? [];
  const looksLikeCompareModelsRequest = COMPARE_MODELS_TRIGGER_PATTERN.test(message) && compareModelTokens.length >= 2;
  console.log("LOOKS LIKE COMPARE MODELS REQUEST:", looksLikeCompareModelsRequest, "| tokens:", compareModelTokens);

  // "Talk a bit faster" / "turn the camera off" / "use my headset mic" —
  // changes a setting directly (see parseSettingsRequest). Checked before
  // wantsModification, whose regex would otherwise take "change your voice"
  // as a personality edit. Not a settings request → carries on as normal.
  // "Which is faster, gemma or qwen 9b?" / "benchmark gemma4:12b" — measures
  // real speed (see runSpeedBenchmark). Needs at least one installed model
  // named, so "how fast is a cheetah" carries on as normal chat. Checked
  // before the settings parser, which would otherwise see "faster".
  const benchmarkModels = BENCHMARK_REQUEST_PATTERN.test(message) && !hasAttachedImage
    ? resolveModelMentions(message, await listPulledModels())
    : [];
  if (benchmarkModels.length > 0) {
    try {
      const reply = await runSpeedBenchmark(benchmarkModels);
      conversationHistory.push(`Assistant${channelTag}: ${reply}`);
      saveHistory();
      return res.json({ response: reply, hasProposedChanges: false });
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    } finally {
      requestInFlight = false;
    }
  }

  const settingsRequest = (looksLikeMeshEditRequest || looksLikeFaceEnrollRequest || looksLikeImageEditRequest || looksLikeCompareModelsRequest)
    ? null
    : await parseSettingsRequest(message);
  if (settingsRequest) {
    try {
      const { reply, clientSettings } = await applyChatSettingsRequest(settingsRequest, channel === "telegram");
      conversationHistory.push(`Assistant${channelTag}: ${reply}`);
      saveHistory();
      return res.json({ response: reply, hasProposedChanges: false, ...(clientSettings ? { clientSettings } : {}) });
    } catch (err: any) {
      return res.status(500).json({ error: err.message });
    } finally {
      requestInFlight = false;
    }
  }

  // "No changes to your personality" / "I didn't change anything" mention the
  // keyword while explicitly saying nothing should happen — without this,
  // they trip wantsModification just as wrongly as "do you remember" tripped
  // it on the word "remember" (see REMEMBER_QUESTION_PATTERN above).
  const NEGATED_MODIFICATION_PATTERN = /\b(no|not|don'?t|didn'?t|without|never)\s+(\w+\s+){0,2}(changes?|modif(y|ication)|updates?)\b/i;

  const keywordSaysModification = !looksLikeMeshEditRequest && !looksLikeFaceEnrollRequest && !looksLikeImageEditRequest && !looksLikeCompareModelsRequest && !NEGATED_MODIFICATION_PATTERN.test(message) && (
    (REMEMBER_QUESTION_PATTERN.test(message) || FORGETFUL_STATEMENT_PATTERN.test(message))
      ? /(modify|change|rewrite|update|edit|improve|refactor|memorize|store|save)/i.test(message)
      : /(modify|change|rewrite|update|edit|improve|refactor|remember|memorize|store|save)/i.test(message)
  );

  // The keywords alone fired on "I'm not asking you to update anything",
  // "I could just update your instructions", "save that list to a file",
  // "how can I improve this function"... — so they're now only a cheap
  // first pass, and the chat model decides from the message (and Noah's
  // last reply, for "yes, update it") whether the user really wants Noah to
  // change himself. ~0.1s, only on messages with one of those words; 32/32
  // on distill/modcheck.ts. If the check fails, the keywords decide as before.
  let wantsModification = keywordSaysModification;
  if (keywordSaysModification) {
    const lastReply = [...conversationHistory].reverse().find(h => h.startsWith("Assistant"))?.replace(/^Assistant[^:]*:\s*/, "").slice(-400);
    try {
      const raw = await callOllamaModel(modificationIntentPrompt({ message, previousReply: lastReply }), 3, CHAT_MODEL, 30000, 0);
      wantsModification = /\bYES\b/i.test(raw);
      console.log(`[modify] trigger word found — model says ${wantsModification ? "YES" : "NO"} (${raw.trim()})`);
    } catch (err: any) {
      console.log(`[modify] check failed (${err.message}) — going by the trigger word`);
    }
  }

  console.log( "WANTS MODIFICATION:", wantsModification );

  // "Remember that my favourite colour is green" — a fact about the user,
  // not a change to Noah's personality. Saved straight into memory.json
  // (the request itself is the approval), the same way an accepted
  // ask-first suggestion is. The git draft/approve flow below refused these
  // whenever the project had uncommitted changes, and memory.json is
  // gitignored anyway, so the draft never showed the change in its diff.
  // Personality changes, and anything the extractor can't turn into a
  // fact, still fall through to that flow unchanged.
  const EXPLICIT_REMEMBER_PATTERN = /\b(remember|memori[sz]e|make a note|note (that|down)|keep in mind that)\b/i;
  const PERSONALITY_TARGET_PATTERN = /\b(personality|yourself|your (tone|style|name|voice|behaviou?r|responses?|replies))\b/i;
  if (wantsModification && EXPLICIT_REMEMBER_PATTERN.test(message) && !PERSONALITY_TARGET_PATTERN.test(message)) {
    const fact = await suggestMemoryFact(message, true);
    if (fact) {
      // Memory is open to anyone, but a guest's facts about themselves must
      // not land on the owner's record: they're filed under the guest's name,
      // or Noah asks who they are first. General facts go in as they are.
      let factKey = fact.key;
      let filedFor: string | null = null;
      if (!(await getAdmin()).admin && /\b(my|mine|me|myself|i|i'm|i've|i'll|i'd)\b/i.test(message)) {
        const who = await resolveSpeaker(message, voiceClip?.speaker.name ?? null);
        if (who.startsWith("?")) {
          const ask = `I don't know who you are yet, so I can't file that under your name. Tell me who you are first ("I'm Sam") and then ask me again.`;
          conversationHistory.push(`Assistant${channelTag}: ${ask}`);
          saveHistory();
          requestInFlight = false;
          return res.json({ response: ask, hasProposedChanges: false });
        }
        if (who.toLowerCase() !== (ownerName() ?? "").toLowerCase()) {
          factKey = `${who.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_${fact.key}`;
          filedFor = who;
        }
      }
      const reply = saveMemoryFact(factKey, fact.value)
        ? (filedFor ? `Got it. I've noted that for ${filedFor}.` : `Got it — I'll remember that ${fact.phrase}.`)
        : "I can't save that right now — there's a drafted memory change waiting for your approval. Approve or discard it, then tell me again.";
      console.log(`[memory] Explicit remember: ${factKey} = ${JSON.stringify(fact.value)}`);
      conversationHistory.push(`Assistant${channelTag}: ${reply}`);
      saveHistory();
      requestInFlight = false;
      return res.json({ response: reply, hasProposedChanges: false });
    }
  }

  const explicitRecallDate = extractDateFromMessage(message);
  const mentionsRecall = RECALL_TRIGGER_PATTERN.test(message);
  const isRecallQuery = !wantsModification && intentSays("RECALL",
    mentionsRecall || (explicitRecallDate !== null && /what|talk|discuss|speak|say/i.test(message))
  );
  // "yesterday" / "this morning" / "on Monday" count only for a recall
  // question — "what's the weather today?" isn't about today's chat.
  const recallDate = explicitRecallDate ?? (isRecallQuery ? extractRelativeDate(message) : null);

  // "What did we talk about on Telegram" narrows a recall (date- or
  // topic-based) to only channel-tagged messages — see channelTag in
  // /api/chat for how the tag gets into archived lines in the first place.
  // A bare topic/date recall with no channel mention stays untouched and
  // searches everything, by design (Noel: topic recall should look at all
  // history unless a channel or date is also given).
  const CHANNEL_TRIGGER_PATTERN = /\b(on telegram|via telegram|in telegram|telegram (conversation|chat|message))\b/i;
  const recallChannel: "telegram" | null = CHANNEL_TRIGGER_PATTERN.test(message) ? "telegram" : null;

  // A follow-up on an already-answered recall query (e.g. "give me specifics", "quote it") — doesn't re-trigger isRecallQuery on its own, but should still get the archived context and the smarter model.
  // Same exclusions as isStickySearchFollowup below and for the same
  // confirmed-live reason — an unrelated, clearly-distinct request landing
  // during this sticky window shouldn't get swallowed by it either.
  // With the intent check: only plain chat can be a follow-up (a camera,
  // status or weather question is something new), and only if the 4B says
  // it carries on from the recall question. A new subject drops the old
  // conversation, same as sticky search results below.
  const couldBeStickyRecallFollowup = !wantsModification && !isRecallQuery && !wantsCameraSnapshot && !wantsCameraLook && !looksLikeMeshEditRequest && !looksLikeFaceEnrollRequest && !looksLikeImageEditRequest && !fusionTriggered(message) && !IMAGE_GEN_TRIGGER_PATTERN.test(message) && stickyRecallTurnsRemaining > 0;
  const isStickyRecallFollowup = couldBeStickyRecallFollowup && (!intent || ((intent === "CHAT" || intent === "BIG") && await isRelatedToLastRecall(message)));
  if (intent && stickyRecallTurnsRemaining > 0 && !isRecallQuery && !isStickyRecallFollowup) {
    stickyRecallContext = "";
    stickyRecallTurnsRemaining = 0;
  }

  // "What does core integrity mean" is answered fine from the general explanation now in personality.txt — but "why isn't it 100%" or "what's down" needs the actual live health state, which the model has no way to
  // know on its own. This always fetches fresh (no sticky reuse): unlike a search result, service health can flip within seconds, so reusing stale
  // status from a previous turn would risk telling the user a service is down when it's since recovered, or vice versa.
  const STATUS_TRIGGER_PATTERN = /\b(core integrity|neural load|model temp|diverg(ence)?[\s_-]?buf(fer)?|system status|what'?s down|which service|is (everything|anything) (down|broken|working|up)|are you (down|working|online)|health check)\b/i;
  const looksLikeStatusQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && intentSays("STATUS", STATUS_TRIGGER_PATTERN.test(message));

  // "Who showed up" / "who's there" needs the vision service's actual
  // current camera state, not a guess — without this, the model has nothing
  // grounded to answer from beyond a proactive greeting that may already be
  // out of its context window, and (confirmed directly) will fabricate an
  // answer rather than say it doesn't know. Same "fetch real data, inject it,
  // let the model phrase the answer" pattern as looksLikeStatusQuery above.
  // Confirmed live: "who do you see right now?", "so you don't see me?" and
  // "who do you see in the camera?" all missed the narrower original and
  // went to plain chat, where the model said it had no camera access.
  const VISION_STATUS_TRIGGER_PATTERN = /\b(who('?s| is| was) (there|here|around|present|watching)|who (just )?(showed up|showing up|walked in|appeared|arrived)|who did you see|who (do|can|could) you (see|spot)|(do|can|could) you (see|spot|recogni[sz]e) (me|anyone|anybody|someone|somebody|him|her|them|us|my face|who)|(don'?t|can'?t|cannot) see me|is (anyone|someone|anybody|somebody) (there|here|on (the )?camera)|who'?s (in|on) (the |my )?(room|frame|view|camera|webcam|screen)|who'?s in front of (the |my )?(camera|webcam|computer|pc|desk|screen)|what (do|can) you see (on|through|in|with) (the |my |your )?(camera|webcam)|what('?s| is| does) (the |my |your )?(camera|webcam) (see|seeing|showing))\b/i;
  const looksLikeVisionStatusQuery = !hasAttachedImage && !wantsCameraSnapshot && !wantsCameraLook && !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && intentSays("CAMERA", VISION_STATUS_TRIGGER_PATTERN.test(message));

  // "What's my GPU" / "how much VRAM do I have" is a factual question about
  // the user's own machine, not about Noah's own operational health —
  // deliberately its own intent rather than folded into
  // looksLikeStatusQuery, which is framed around service uptime ("Core
  // Integrity: X%") and would otherwise need to grow broader in a way that
  // risks exactly the kind of cross-trigger collision already found once
  // this session (the sticky-search-followup bug).
  const HARDWARE_TRIGGER_PATTERN = /\b(what'?s my (gpu|hardware|vram)|how much vram|what gpu (do i have|am i running)|my (graphics|video) card|check my hardware)\b/i;
  const looksLikeHardwareQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && intentSays("HARDWARE", HARDWARE_TRIGGER_PATTERN.test(message));

  // "What models can I run" — combines real data (already-pulled models,
  // via listPulledModels' actual file sizes) with OLLAMA_MODEL_VRAM_TABLE's
  // necessarily-approximate suggestions for what else would fit. Same
  // "own intent, not folded into status" reasoning as hardware above.
  const MODEL_RECOMMEND_TRIGGER_PATTERN = /\b(what models? (can|could|should) i run|recommend(ed)? (a |an )?(ollama )?model|which models? (fit|would fit)|models? for my (gpu|hardware|vram))\b/i;
  const looksLikeModelRecommendQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && intentSays("MODELS", MODEL_RECOMMEND_TRIGGER_PATTERN.test(message));

  // "Give me today's headlines" is a news-digest request, not a factual
  // lookup — it gets its own trigger and its own fetch path (SearXNG's news
  // category + day filter) rather than a plain web search, which just
  // surfaces static homepages for a bare term like "headlines".
  const HEADLINES_TRIGGER_PATTERN = /\b(headlines|breaking news|today'?s news|news today|on the news|what'?s (been )?reported|happening in the world)\b/i;
  const looksLikeHeadlinesQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && intentSays("NEWS", HEADLINES_TRIGGER_PATTERN.test(message));

  const SEARCH_TRIGGER_PATTERN = /\b(latest news|who won|release date|launch date|premiere date|when('s| is| does| will).{0,30}(come out|coming out|releas(e|ing)|drop(ping)?|launch(ing)?|premier(e|ing))|current (weather|price|score|exchange rate)|how much (is|does|would)|price of|what'?s the weather|weather (today|forecast|right now))\b/i;
  // Weather gets real forecast numbers from Open-Meteo (weather.ts) instead
  // of a web search, whose snippets never had the high/low/rain chance —
  // every weather answer used to end in "check the Met Office link". These
  // turns stay ordinary chat turns otherwise (the router picks the model,
  // and Noah can still search if the forecast doesn't cover the question).
  const WEATHER_TRIGGER_PATTERN = /\b(weather|forecast|temperatures?|how (hot|cold|warm)|(chance of|going to|gonna|will it|is it) rain|raining|rainy|snow(ing|y)?|windy|umbrella|sunny|frosty?|highs? and lows?)\b/i;
  const looksLikeWeatherQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !hasAttachedImage &&
    intentSays("WEATHER", WEATHER_TRIGGER_PATTERN.test(message) && !/\b(gpu|cpu|graphics card|vram|computer|pc|laptop|model temp)/i.test(message));

  const looksLikeSearchQuery = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeWeatherQuery && intentSays("SEARCH", SEARCH_TRIGGER_PATTERN.test(message));

  // "Do a deep research report on X": about ten minutes of reading, so it needs the keywords as well as the label.
  const looksLikeResearchRequest = !hasAttachedImage && !wantsModification && intentAllows(["RESEARCH"], RESEARCH_TRIGGER_PATTERN.test(message));

  // "What song is this?": the page records a few seconds (or Telegram is asked for a voice note) and
  // /api/song sends the clip to AudD. Only with a key the owner added; otherwise Noah says how.
  const looksLikeSongRequest = !hasAttachedImage && !wantsModification && !looksLikeResearchRequest && intentAllows(["SONG"], SONG_TRIGGER_PATTERN.test(message));

  // A follow-up on an already-answered search or headlines request (e.g.
  // "give me the link to the sites you used", "which one said that") —
  // needs the same results (with real URLs) rather than the model
  // improvising from its own summary. Confirmed live: without the explicit
  // mesh-edit/face-enroll/image-edit/fusion/image-gen exclusions below, an
  // unrelated request landing right after a search/headlines exchange (e.g.
  // "make me an image of a cyberpunk diner" a couple of turns after asking
  // for headlines) got swallowed into this sticky-followup path instead of
  // ever reaching its own, much more specific trigger pattern. The first
  // three flags are already computed by this point in the file and can be
  // referenced directly; FUSION_TRIGGER_PATTERN/IMAGE_GEN_TRIGGER_PATTERN
  // are tested directly (not via looksLikeFusionRequest/looksLikeImageGenRequest,
  // which aren't computed yet) for the same TDZ-ordering reason
  // looksLikeImageEditRequest carries its own self-contained exclusion above.
  const couldBeStickySearchFollowup = !wantsModification && !isRecallQuery && !wantsCameraSnapshot && !wantsCameraLook && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeSearchQuery && !looksLikeWeatherQuery && !looksLikeMeshEditRequest && !looksLikeFaceEnrollRequest && !looksLikeImageEditRequest && !fusionTriggered(message) && !IMAGE_GEN_TRIGGER_PATTERN.test(message) && stickySearchTurnsRemaining > 0;
  // Only actually a follow-up if it's about what was searched. A new
  // subject drops the old results altogether, so it (and later messages)
  // get normal handling — including a fresh search if needed.
  const isStickySearchFollowup = couldBeStickySearchFollowup && await isRelatedToLastSearch(message);
  if (couldBeStickySearchFollowup && !isStickySearchFollowup) {
    stickySearchContext = "";
    stickySearchTurnsRemaining = 0;
    stickySearchTopic = "";
  }

  const looksLikeFusionRequest = !looksLikeMeshEditRequest && !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeSearchQuery && !isStickySearchFollowup && intentAllows(["3D", "IMAGE"], fusionTriggered(message));

  // A Fusion request either describes explicit parametric geometry (shape
  // words, dimensions) — handled by the existing code-generation path — or
  // names a real-world subject with none of that vocabulary (e.g. "a 3d
  // model of spiderman"), which the model can't write CAD code for at all.
  // Those instead go through the image-to-3D pipeline: find a reference
  // photo, run it through a local image-to-mesh model, import the result.
  // Removal requests always stay on the code path (there's no image
  // involved in deleting existing bodies).
  const REMOVAL_VERB_PATTERN = /\b(remove|delete|clear)\b/i;
  // Deliberately excludes bare dimension mentions (e.g. "5cm") — a named
  // subject like "a fox, make it 5cm tall" should still go through the
  // image pipeline; only an actual shape word means parametric CAD code.
  const SHAPE_WORD_PATTERN = /\b(cylinder|box|cube|sphere|cone|rectangle|pyramid|prism|torus|ring|tube|wedge|radius|diameter|extrude|revolve|fillet|chamfer)\b/i;
  const looksLikeImageFusionRequest = looksLikeFusionRequest && !REMOVAL_VERB_PATTERN.test(message) && !SHAPE_WORD_PATTERN.test(message);
  const looksLikeParametricFusionRequest = looksLikeFusionRequest && !looksLikeImageFusionRequest;

  // Checked against every other trigger pattern in this file
  // (FUSION_TRIGGER_PATTERN, SEARCH_TRIGGER_PATTERN, HEADLINES_TRIGGER_PATTERN,
  // STATUS_TRIGGER_PATTERN, POSE_REFERENCE_PATTERN) — no overlapping
  // vocabulary, so !looksLikeFusionRequest below is just the same "exclude
  // everything computed before it" convention every flag here follows, not
  // a sign of real collision risk.
  // !looksLikeImageEditRequest matters here, not just for consistency —
  // IMAGE_GEN_TRIGGER_PATTERN's "make ... photo" actually matches "make
  // this photo darker," so without this an attached-photo mood request
  // would tie with plain text-to-image generation.
  const looksLikeImageGenRequest = !looksLikeMeshEditRequest && !looksLikeImageEditRequest && !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeSearchQuery && !isStickySearchFollowup && !looksLikeFusionRequest && intentAllows(["IMAGE"], IMAGE_GEN_TRIGGER_PATTERN.test(message));
  console.log("LOOKS LIKE IMAGE GEN REQUEST:", looksLikeImageGenRequest);

  // Ollama's "thinking" mode measurably improves how carefully the model reasons through a request, but costs ~10-15+ seconds of extra latency
  // per response (tested directly: a trivial one-sentence question took
  // 15.5s with it on vs ~1-2s off) — far too slow to enable by default, but worth it when the user explicitly asks for more thoroughness.
  const DIG_DEEPER_PATTERN = /\b(dig deeper|dig into (that|this|it)|look into (that|this|it) more|go deeper|expand on (that|this|it)|elaborate( on (that|this|it))?)\b/i;
  const wantsDeeperThinking = DIG_DEEPER_PATTERN.test(message);

  console.log("IS RECALL QUERY:", isRecallQuery);
  console.log("IS STICKY RECALL FOLLOWUP:", isStickyRecallFollowup, "| turns remaining:", stickyRecallTurnsRemaining);
  console.log("LOOKS LIKE STATUS QUERY:", looksLikeStatusQuery);
  console.log("LOOKS LIKE VISION STATUS QUERY:", looksLikeVisionStatusQuery);
  console.log("LOOKS LIKE HARDWARE QUERY:", looksLikeHardwareQuery);
  console.log("LOOKS LIKE MODEL RECOMMEND QUERY:", looksLikeModelRecommendQuery);
  console.log("LOOKS LIKE HEADLINES QUERY:", looksLikeHeadlinesQuery);
  console.log("LOOKS LIKE SEARCH QUERY:", looksLikeSearchQuery);
  console.log("IS STICKY SEARCH FOLLOWUP:", isStickySearchFollowup, "| turns remaining:", stickySearchTurnsRemaining);
  console.log("LOOKS LIKE FUSION REQUEST:", looksLikeFusionRequest, "| parametric:", looksLikeParametricFusionRequest, "| image-based:", looksLikeImageFusionRequest);
  console.log("WANTS DEEPER THINKING:", wantsDeeperThinking);

  // Short messages like ("hi", "thanks", "ok") are never complex on keyword grounds alone —
  // skip straight to the fast model rather than utilize the smart model to decrease latency
  // Modification requests still go to the smart model regardless of length, since
  // they need to reliably produce structured JSON output.
  const wordCount = message.trim().split(/\s+/).length;

  // Same negation chain isPlainChatTurn uses further down (it can't be
  // referenced directly here — isComplex, which needs this, is computed
  // before isPlainChatTurn exists) — a document question is exactly a
  // plain chat turn that also happens to have a document active, so it
  // sits at the bottom of the same priority cascade and can't collide
  // with anything above it.
  const looksLikeDocumentQuestion = hasActiveDocument && !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeSearchQuery && !isStickySearchFollowup && !looksLikeFusionRequest && !looksLikeImageGenRequest;
  console.log("LOOKS LIKE DOCUMENT QUESTION:", looksLikeDocumentQuestion);

  const ruleSaysComplex = wantsModification || isRecallQuery || isStickyRecallFollowup || looksLikeStatusQuery || looksLikeVisionStatusQuery || looksLikeHardwareQuery || looksLikeModelRecommendQuery || looksLikeHeadlinesQuery || looksLikeSearchQuery || isStickySearchFollowup || looksLikeFusionRequest || looksLikeMeshEditRequest || looksLikeImageGenRequest || looksLikeImageEditRequest || looksLikeDocumentQuestion || (
    wordCount > 5 && /(typescript|javascript|debug|refactor|git|branch)/i.test(message)
  );

  // Turns no rule claimed: the chat model itself decides whether it's plain
  // chat or needs the bigger model — tool use (MCP), code, or careful
  // reasoning. noah:4b got 40/40 on distill/routecheck.ts at ~250 ms. This
  // replaces sending every turn to the bigger model whenever MCP is
  // connected (the small model would narrate using a tool without emitting
  // the [MCP_TOOL: ...] tag); if the check fails, that's still the fallback.
  // Image questions are answered by CODE_MODEL directly, so skip them.
  let isComplex = ruleSaysComplex;
  if (!ruleSaysComplex && intent && !hasAttachedImage) {
    // Already decided by the intent check above — no second call. Anything
    // the 4B filed under a topic that wasn't acted on (a SETTINGS or MEMORY
    // message the other checks passed on, a stray label on "yes please"
    // to a file offer) gets the bigger model to be safe; only plain chat
    // and weather stay small.
    isComplex = !(intent === "CHAT" || intent === "WEATHER");
    console.log(`[route] ${isComplex ? "BIG" : "SMALL"} (from intent ${intent})`);
  } else if (!ruleSaysComplex && !hasAttachedImage) {
    // Only the end of the last reply — that's where an offer ("want me to
    // save that to a file?") sits, and long replies would slow the check.
    const previousReply = [...conversationHistory].reverse().find(h => h.startsWith("Assistant"))?.replace(/^Assistant[^:]*:\s*/, "").slice(-400);
    try {
      // 30s: if the chat model was unloaded after idling, this call pays its
      // reload (seen taking 4-13s here), which a SMALL reply would need anyway.
      const raw = await callOllamaModel(routePrompt({ message, tools: getMcpToolSummary(), previousReply }), 5, CHAT_MODEL, 30000, 0);
      isComplex = /\bBIG\b/i.test(raw);
      console.log(`[route] ${isComplex ? "BIG" : "SMALL"} (${raw.trim()})`);
    } catch (err: any) {
      isComplex = hasMcpTools();
      console.log(`[route] check failed (${err.message}) — using ${isComplex ? "BIG" : "SMALL"}`);
    }
  }

  const selectedModel = isComplex? CODE_MODEL: CHAT_MODEL;

  const modificationTarget = /(remember|memory|memorise|memorize|store this|save this)/i.test(message) ? "memory.json": "personality.txt";

  const modificationInstructions = wantsModification ?
  `
  You are N.O.A.H., a self-modifying assistant.

  The user's requested modification target is: ${modificationTarget}

  CRITICAL: every response that includes "modifications" MUST also include a "commit" object at the top level, alongside "modifications" — not inside it. This applies to every single modification example below, with no exceptions.

  {
    "commit": {
      "title": "concise Conventional Commit title, e.g. feat(personality): ...",
      "body": "one sentence on why the change was made"
    },
    "modifications": [ ... ]
  }

  The following files may be modified:

  ${Array.from(ALLOWED_FILES).map(f => `- ${f}`).join("\n")}

  The modification actions work for ANY allowed file.

  Available actions:
  - replace_text
  - append_file
  - set_json_value

  Use replace_text when changing existing content.

  Example (note the required "commit" object):

  {
    "commit": {
      "title": "feat(personality): expand default detail level",
      "body": "User asked for more detail by default."
    },
    "modifications": [
      {
        "action": "replace_text",
        "file": "personality.txt",
        "match": "Be concise by default.",
        "replace": "Be concise by default, but use more detail when asked to explain something."
      }
    ]
  }

  Use append_file when adding new content without changing existing content.

  Example (note the required "commit" object):

  {
    "commit": {
      "title": "feat(personality): add casual tone instruction",
      "body": "User asked for a more casual tone."
    },
    "modifications": [
      {
        "action": "append_file",
        "file": "personality.txt",
        "content": "Keep things casual with the user."
      }
    ]
  }
  When using append_file:
  - content must contain ONLY the new text being added.
  - Do NOT include existing file contents.
  - Do NOT rewrite the file.
  - Do NOT repeat existing instructions.

  Prefer JSON modifications whenever possible.

  For JSON files, prefer set_json_value.

  Example (note the required "commit" object):

  {
    "commit": {
      "title": "chore(memory): update birthday fact",
      "body": "User corrected their stored birthday."
    },
    "modifications": [
      {
        "action": "set_json_value",
        "file": "memories/memory.json",
        "path": "facts.birthday",
        "value": "January 3rd"
      }
    ]
  }

  For large structural rewrites, you may still use:

  [UPDATE: filename]

  \`\`\`text
  complete file contents
  \`\`\`

  Rules:
  - Output a complete replacement file
  - Do NOT output UPDATE blocks for normal chat
  - Do NOT modify files unless explicitly requested
  - When modifying personality.txt, ONLY replace the contents of personality.txt.
  - Do NOT include System Instruction, CURRENT MEMORY, READ ONLY MEMORY CONTEXT, User Request, or any prompt text in the file.
  -  Do not modify existing instructions unless the user explicitly asks to change them.
  - Use append_file when adding a new instruction.
  - REMINDER: include the top-level "commit" object every time "modifications" is present, as shown in every example above.
  `
  : "";

  // Not anchored to the whole string: smaller local models routinely ignore
  // "respond with EXACTLY this and nothing else" and wrap the tag in prose
  // anyway. Matching anywhere in the response catches it regardless, and the
  // surrounding prose gets discarded once we detect it (see below).
  const SEARCH_TAG_PATTERN = /\[SEARCH:\s*([^\]]+)\]/i;

  // Same "not anchored, tolerate surrounding prose" reasoning as
  // SEARCH_TAG_PATTERN above. The JSON argument blob is matched separately
  // (greedy first-{-to-last-} over the whole response, same technique used
  // for the self-modification JSON block and the system panel's pros/cons
  // JSON) rather than folded into this regex, since a non-greedy match here
  // would break on any tool whose arguments schema itself contains a nested
  // object.
  const MCP_TOOL_TAG_PATTERN = /\[MCP_TOOL:\s*([^\]]+)\]/i;

  // Recall queries already have their own dedicated context (archived
  // conversations) and their "I have no record of that day" replies would
  // otherwise false-positive as uncertainty below — the search fallback only
  // makes sense for genuine open-ended chat turns, not those paths.
  const isPlainChatTurn = !wantsModification && !isRecallQuery && !isStickyRecallFollowup && !looksLikeStatusQuery && !looksLikeVisionStatusQuery && !looksLikeHardwareQuery && !looksLikeModelRecommendQuery && !looksLikeHeadlinesQuery && !looksLikeSearchQuery && !isStickySearchFollowup && !looksLikeFusionRequest && !looksLikeImageGenRequest && !looksLikeImageEditRequest;

  // The explicit "not local files/tools" carve-out was added after live
  // testing: with MCP tools also available, the model twice defaulted to
  // [SEARCH: ...] for a question about a local file's contents (even
  // running a real, useless web search for it) instead of the correct
  // [MCP_TOOL: ...] — the two conventions need to be told apart explicitly,
  // not left for the model to infer from context alone.
  // Also given on turns that already have search results (a search-trigger
  // message, or a follow-up to one): seen live, when those results didn't
  // have what was asked ("the high and low tomorrow"), Noah could only say
  // "let me search for that now" — he had no way to actually search, so he
  // promised it turn after turn and never did. The follow-up call after a
  // search has these instructions taken out again, so this can't loop.
  const searchAllowed = isPlainChatTurn || isStickySearchFollowup || looksLikeSearchQuery;
  const searchInstructions = searchAllowed ? `
  If answering requires current or real-world information you don't already know — release dates, sports results, news, prices, "when does X come out", "who won Y" — do not guess or make something up. Instead, respond with EXACTLY this and nothing else, no other words:

  [SEARCH: concise web search query]

  Only use this when you genuinely need up-to-date or factual information you're not confident about. Do not use it for questions about past conversations, anything you already know, or yourself — your instructions, personality, settings, models or how you work are all answered from this prompt, never from the web.${hasMcpTools() ? " Never use this for local files or anything covered by the tools listed below — a web search cannot read local files or reach local tools; use [MCP_TOOL: ...] for those instead." : ""}${isStickySearchFollowup || looksLikeSearchQuery ? " If the search results shown above don't answer the question, search again with a better query using that tag." : ""}
  Never say you are going to search or check something, and never ask whether you should — if a search is needed, reply with the tag right now; otherwise answer with what you have.
  ` : "";

  // Empty when no MCP servers are configured/connected (getMcpToolsDescription
  // returns "" in that case) — no prompt bloat for the common case where MCP
  // isn't set up at all. Same tag-based convention as searchInstructions
  // above rather than Ollama's native tool-calling API, which only exists on
  // /api/chat — this whole file is built around /api/generate's single
  // flattened prompt string, so a hand-rolled, model-agnostic tag is the
  // consistent choice here, not a workaround.
  const mcpInstructions = isPlainChatTurn ? getMcpToolsDescription() : "";

  // Said aloud by someone other than the owner (recognised by voice): talk
  // to them, not to the owner. Silent for the owner and for voices Noah
  // doesn't know — a missed match shouldn't make him treat the owner as a guest.
  const voiceOwner = ownerName();
  const voiceContext = voiceClip?.speaker.name && voiceOwner && voiceClip.speaker.name.toLowerCase() !== voiceOwner.toLowerCase()
    ? `This message was spoken aloud, and voice recognition says the speaker is ${voiceClip.speaker.name}, not ${voiceOwner}. Talk to ${voiceClip.speaker.name}; don't assume what you know about ${voiceOwner} applies to them. Never say that you recognised them by their voice, and never say whose voices you have learned.\n\n`
    : "";

  const metaSystemInstruction = (

    `Today's date is ${new Date().toDateString()}. Use this as "today" for any date-relative reasoning or search queries — do not assume a different year from training data.\n\n` +

    `The complete contents of personality.txt are:\n\n` + `${personality}\n\n` +

    `READ ONLY MEMORY CONTEXT (not part of personality.txt):\n\n` +
    `${memory}\n\n`   +
    `CURRENT MEMORY is provided for reference.\n` +
    `Do not copy it into personality.txt.\n` +
    `Only modify memory.json when the user's requested modification target is memory.json.\n\n`+
    voiceContext +
    `The information in CURRENT MEMORY contains persistent facts and should be treated as true unless the user explicitly corrects them.\n\n` +
    // Saving facts happens outside this reply (an explicit "remember ..."
    // draft, or the ask-first offer appended after it) — without this the
    // model would happily say "I'll note that" while nothing is stored.
    (wantsModification ? "" : `Never say you have saved, noted, stored or will remember something — you can't save anything in this reply. If the user mentions a personal detail, just respond to it naturally.\n\n`) +
    // Settings requests that were recognised never reach this prompt (see
    // parseSettingsRequest), so any that do were missed — don't fake them.
    // Without this the model quoted made-up tokens/sec figures and offered a
    // test it then said it couldn't run.
    // Was "offer to benchmark them" with no limit — Noah then tacked "Want
    // me to benchmark it?" onto nearly every mention of a model (4 times in
    // one day, unasked).
    `You can measure the real speed of the AI models installed on this PC. Only when the user asks how fast models are or which is faster: don't quote speed numbers from memory — offer to benchmark them, e.g. "Want me to benchmark gemma4:12b and qwen3.5:9b now?" (a yes runs it). Don't offer a benchmark otherwise — not just because a model was mentioned, changed or upgraded. The benchmark only measures speed. You cannot run reasoning, accuracy or quality tests — for answer quality, suggest the user say "compare gemma4:12b and qwen3.5:9b on: <a question>" to see both models answer it side by side.\n\n` +
    // "Only if the user is asking you to change" — seen live: "I upgraded
    // your speech today, it should be quicker now" got "I didn't catch which
    // setting to change".
    // The "didn't catch it" advice is only included when the message looks
    // like a settings request the parser couldn't make sense of — given on
    // every turn, the 4B applied it to plain remarks too, even with "only if
    // they're asking" spelled out.
    `You save a correction only through a separate step that replies by itself, and it did not for this message. So never say you have noted or learned something from a correction, or that you will read such messages differently from now on; just apologise if you got it wrong and help.\n\n` +
    `Never say you have changed a setting (your voice, speaking speed, camera, microphone, speaker, spoken replies).` +
    (SETTINGS_TOPIC_PATTERN.test(message) && SETTINGS_REQUEST_PATTERN.test(message)
      ? ` If the user is asking you to change one of these, say you didn't catch which setting to change and suggest phrasing it like "turn the camera off" or "talk faster", or using the SETTINGS panel.`
      : "") + `\n\n` +
    // Seen live: "Got it — I'll switch off Gemma 12b" (he can't), "I just
    // checked the latest data" (no search happened).
    `Only say you have done something — searched, checked a website or the latest data, read a file, switched or turned off a model, changed anything — if it actually happened and its result is shown in this prompt. Never claim or promise an action you can't do in this reply; if the user tells you about a change they made (a new model, an upgrade), just acknowledge it.\n\n` +
    // Seen live: "I can't generate images directly" (he can), then "I'm
    // starting the mesh generation now" when nothing had started.
    `You can recognise people by their voice, and by their face while the camera is on: "learn my voice" makes you listen for about 20 seconds and learn it, and while the camera sees one person you keep learning their voice as they talk to you. So never say you can't recognise voices. You never say whose voices or faces you have learned except to the owner. It is a soft guard, not a lock: a recording or a photo could fool it. Learning their voice while the camera sees them stops only when the camera is off; there is no other switch or command for it, so never invent one.\n\n` +

    agentModeNote(message, filesystemToolFolder()) +
    openModelRule(openEditableModel(openModelId), picked) +
    (has3DModel() ? "" : `You cannot make 3D models of real subjects: that part isn't installed, because the licence of the 3D model software doesn't allow it to be shipped with you (it has nothing to do with what is being modelled). Never offer to, whatever follows. `) +
    `You can generate pictures and make 3D models, but only through your own tools, which start by themselves when the user asks plainly ("generate a picture of X", "make a 3D model of X") — they didn't start for this message, and nothing you write here can start them. So never say you are making, generating or starting one. If the user seems to want one, ask instead, naming it: "Want me to make a 3D model of X?" — a yes will start it.\n\n` +
    // Seen live: "they're fixed by the platform", "I don't have visibility
    // into my system instructions" — both false.
    `The user built you and can change your instructions, personality, code and models whenever they like. This prompt is your system instructions: if they ask what it says (including the rules about web search, tools or files), explain those parts in your own words. Never claim you can't see them or that they're fixed by a platform. When describing them, never write out a [SEARCH: ...] or [MCP_TOOL: ...] tag with its square brackets — writing a tag runs it; describe it instead, e.g. "I reply with a SEARCH tag and a query".\n\n` +

    modificationInstructions +
    searchInstructions +
    mcpInstructions

  );

  try {
    const controller = new AbortController();

    // Was 90s — too tight for Fusion code generation specifically, which can
    // legitimately take well over a minute if the model rambles through a
    // harder multi-step request (observed directly: sometimes 6-7s, sometimes
    // much longer for the exact same prompt, since temperature>0 means it
    // isn't deterministic). A slow-but-correct response beats a hard abort
    // that forces a retry from scratch. This timeout is shared by every
    // request type, not just Fusion ones, so a truly stuck Ollama call now
    // takes longer to surface as an error too — an acceptable tradeoff here.
    const timeout = setTimeout(() => {
      controller.abort();
    }, 180000);

    async function callOllama(prompt: string, numPredict: number, think: boolean = false, images?: string[], model: string = selectedModel, signal: AbortSignal = controller.signal): Promise<string> {
      const res = await fetch(OLLAMA_URL, {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model,
          prompt,
          stream: false,
          think,
          ...keepAliveFor(model),
          // Ollama's vision models take images as a flat array of raw
          // base64 strings (no data: URI prefix) alongside the prompt.
          ...(images && images.length > 0 ? { images } : {}),
          options: {
            num_predict: numPredict,
            // Left at Ollama's default (4096) this silently truncates from the
            // front of the prompt once personality + memory + recall context +
            // history + num_predict's reserved space exceed it — which drops
            // exactly the archived conversation recall depends on. Give it
            // enough headroom for that plus room to grow as archives pile up.
            num_ctx: 16384,
            temperature: 0.3
          }
        })
      });
      if (!res.ok) throw new Error(`Ollama connection failed: HTTP ${res.status} ${await res.text().catch(() => "")}`.trim());
      const data = await res.json() as { response: string };
      return data.response;
    }

    // Same call as callOllama, but streamed: when the web UI asked for a
    // streamed reply (and this isn't a modification turn, whose raw JSON /
    // [UPDATE:] output must never be shown), text is sent to it as the model
    // writes, so it can appear and be spoken sentence by sentence instead of
    // after the whole answer (measured: 4-6s for a few hundred tokens). A
    // reply can be a [SEARCH: ...] or [MCP_TOOL: ...] tag instead of an
    // answer, so anything from a "[" that could still turn into one of those
    // is held back, and once one is seen nothing more is sent — the turn then
    // continues exactly as before, with the follow-up call streamed instead.
    // Returns the full text either way, so everything after it is unchanged.
    const canStream = wantsStream && !wantsModification;
    async function callOllamaStreamed(prompt: string, numPredict: number, think: boolean): Promise<string> {
      if (!canStream) return withPurpose("writing the answer", () => callOllama(prompt, numPredict, think));
      const startedAt = Date.now();
      let firstTextAt = 0;
      let stats: { load_duration?: number; prompt_eval_count?: number; prompt_eval_duration?: number; eval_count?: number; eval_duration?: number } | null = null;
      const ollamaRes = await fetch(OLLAMA_URL, {
        method: "POST",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: selectedModel,
          prompt,
          stream: true,
          think,
          ...keepAliveFor(selectedModel),
          options: { num_predict: numPredict, num_ctx: 16384, temperature: 0.3 }
        })
      });
      if (!ollamaRes.ok || !ollamaRes.body) throw new Error(`Ollama connection failed: HTTP ${ollamaRes.status} ${await ollamaRes.text().catch(() => "")}`.trim());

      let full = "";
      let sentUpTo = 0;
      let sawTag = false;
      const send = () => {
        if (sawTag) return;
        let safeEnd = full.length;
        for (let i = full.indexOf("[", sentUpTo); i !== -1; i = full.indexOf("[", i + 1)) {
          const rest = full.slice(i).toUpperCase();
          if (/^\[(SEARCH|MCP_TOOL):/.test(rest)) { sawTag = true; safeEnd = i; break; }
          if ("[SEARCH:".startsWith(rest) || "[MCP_TOOL:".startsWith(rest)) { safeEnd = i; break; }
        }
        if (safeEnd > sentUpTo) {
          streamWrite({ type: "delta", text: full.slice(sentUpTo, safeEnd) });
          sentUpTo = safeEnd;
        }
      };

      const reader = ollamaRes.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let newline: number;
        while ((newline = pending.indexOf("\n")) !== -1) {
          const line = pending.slice(0, newline).trim();
          pending = pending.slice(newline + 1);
          if (!line) continue;
          const chunk = JSON.parse(line) as { response?: string; error?: string; done?: boolean; load_duration?: number; prompt_eval_count?: number; prompt_eval_duration?: number; eval_count?: number; eval_duration?: number };
          if (chunk.error) throw new Error(`Ollama error: ${chunk.error}`);
          if (chunk.response) {
            full += chunk.response;
            const before = sentUpTo;
            send();
            if (!firstTextAt && sentUpTo > before) firstTextAt = Date.now();
          }
          if (chunk.done) stats = chunk;
        }
      }
      // A trailing partial "[SEAR" that never became a tag is real text.
      if (!sawTag && sentUpTo < full.length) {
        streamWrite({ type: "delta", text: full.slice(sentUpTo) });
        if (!firstTextAt) firstTextAt = Date.now();
      }
      // Where a slow reply's time went: loading the model, reading the
      // prompt (uncached part), or writing the answer.
      const secs = (ns?: number) => ((ns ?? 0) / 1e9).toFixed(2);
      console.log(`[stream] ${selectedModel}: first text ${firstTextAt ? ((firstTextAt - startedAt) / 1000).toFixed(2) + "s" : "never (tag)"}, done ${((Date.now() - startedAt) / 1000).toFixed(2)}s` +
        ` | load ${secs(stats?.load_duration)}s, prompt ${stats?.prompt_eval_count ?? "?"} tok in ${secs(stats?.prompt_eval_duration)}s, answer ${stats?.eval_count ?? "?"} tok in ${secs(stats?.eval_duration)}s`);
      noteModelCall(selectedModel, Date.now() - startedAt, false, "writing the answer");
      return full;
    }

    // "What song is this?" (songs.ts). The recording itself arrives later at /api/song.
    if (looksLikeSongRequest) {
      const hasKey = songServiceReady(process.env.AUDD_API_TOKEN, shazamHelper());
      const songAsk = !hasKey ? songReply({ ok: false, kind: "no-key", detail: "" }) : channel === "telegram" ? SONG_TELEGRAM_REPLY : SONG_LISTEN_REPLY;
      conversationHistory.push(`Assistant${channelTag}: ${songAsk}`);
      saveHistory();
      clearTimeout(timeout);
      return res.json({
        response: songAsk,
        hasProposedChanges: false,
        ...(hasKey ? (channel === "telegram" ? { awaitSong: true } : { listenForSong: true }) : {})
      });
    }

    // A deep research report (research.ts): plan, search, read the pages, write it up. It holds the
    // chat for about ten minutes like a 3D model does, and questions asked meanwhile get jobStatusReply.
    if (looksLikeResearchRequest) {
      const topic = extractResearchTopic(message);
      if (!topic) {
        const ask = "What should the research report be about? Ask me again with the topic in it, like \"do a deep research report on heat pumps\" — it takes about ten minutes.";
        conversationHistory.push(`Assistant${channelTag}: ${ask}`);
        saveHistory();
        clearTimeout(timeout);
        return res.json({ response: ask, hasProposedChanges: false });
      }
      startJob(res, "research report", `a research report on "${topic}"`);
      // Telegram waits for one reply with no progress lines, so send the headers now or its fetch gives up after five minutes.
      if (!canStream) { res.status(200); res.setHeader("Content-Type", "application/json; charset=utf-8"); res.flushHeaders(); }
      const finish = (body: Record<string, unknown>) => (res.headersSent && !streamStarted) ? (res.end(JSON.stringify(body)), res) : res.json(body);
      const onStep = (step: string) => {
        jobStep(step);
        if (canStream) streamWrite({ type: "reset", status: `Researching "${topic}" — ${step}...` });
      };
      onStep("planning the research");

      let research: Awaited<ReturnType<typeof runResearch>>;
      try {
        research = await runResearch(topic, { reportsDir: REPORTS_DIR, onStep });
      } catch (err: any) {
        console.error("[research] failed:", err);
        research = { ok: false, reason: err.message, stats: { questions: 0, pagesTried: 0, pagesRead: 0, snippets: 0 } };
      }

      let researchReply: string;
      if (research.ok) {
        jobSucceeded();
        const pages = research.stats.pagesRead;
        researchReply = channel === "telegram"
          ? `Your research report on ${topic} is done — I read ${pages} page${pages === 1 ? "" : "s"}. The short answer: ${research.shortAnswer} The full report is saved on your PC as reports/${research.name}.md.`
          : `Your research report on ${topic} is done — I read ${pages} page${pages === 1 ? "" : "s"}. The short answer: ${research.shortAnswer} The full report, with its sources, is behind the button.`;
      } else {
        researchReply = `I couldn't finish the research report on "${topic}": ${research.reason}`;
      }
      console.log(`[research] ${research.ok ? `done: reports/${research.name}.md` : `gave up: ${research.reason}`} (${JSON.stringify(research.stats)})`);

      conversationHistory.push(`Assistant${channelTag}: ${researchReply}`);
      saveHistory();
      clearTimeout(timeout);
      return finish({
        response: researchReply,
        hasProposedChanges: false,
        ...(research.ok ? { reportUrl: `/reports/${research.name}`, reportTitle: research.title } : {})
      });
    }

    // Model comparison is checked before every other early-return
    // path — its trigger (the word "compare"/"vs"/"versus" AND 2+
    // colon-form model tokens like "qwen3.5:9b") is distinctive enough
    // that it doesn't need to compete for priority with anything else in
    // this cascade, so it gets first refusal unconditionally.
    if (looksLikeCompareModelsRequest) {
      const [modelA, modelB] = compareModelTokens.slice(0, 2);
      const ignoredModelNote = compareModelTokens.length > 2
        ? ` (ignored the rest: ${compareModelTokens.slice(2).join(", ")} — comparisons are limited to 2 models at a time)`
        : "";

      const pulled = await listPulledModels();
      const pulledNames = new Set(pulled.map(m => m.name));
      const missing = [modelA, modelB].filter(m => !pulledNames.has(m));

      if (missing.length > 0) {
        const availableList = pulled.length > 0 ? pulled.map(m => m.name).join(", ") : "(none pulled)";
        const compareReplyText = `I don't have ${missing.join(" and ")} pulled, so I can't run that comparison. Models available locally: ${availableList}.`;
        conversationHistory.push(`Assistant: ${compareReplyText}`);
        saveHistory();
        clearTimeout(timeout);
        return res.json({ response: compareReplyText, hasProposedChanges: false });
      }

      const promptExtractionPrompt = compareQuestionPrompt(message);
      // CHAT_MODEL rather than this turn's model: noah:4b is trained for this.
      const rawComparePrompt = await callOllama(promptExtractionPrompt, 40, false, undefined, CHAT_MODEL);
      const comparePrompt = rawComparePrompt.replace(/["'\n]+/g, " ").trim() || message;
      console.log("EXTRACTED COMPARISON PROMPT:", comparePrompt);

      const comparison = await runModelComparison(modelA, modelB, comparePrompt);
      const compareReplyText = `Here's how ${modelA} and ${modelB} answered "${comparePrompt}"${ignoredModelNote}:`;

      conversationHistory.push(`Assistant: ${compareReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({ response: compareReplyText, comparison, hasProposedChanges: false });
    }

    // Fusion 360 model generation is handled as its own early-return path —
    // it needs a narrowly-scoped code-generation prompt (not the general
    // chat/personality prompt), a real side effect (executing in a running
    // Fusion session via the bridge add-in), and a result-shaped response —
    // none of which fit the JSON-modification/recall/search pipeline below.
    if (looksLikeParametricFusionRequest) {
      const fusionPrompt = `You are generating Python code for Autodesk Fusion 360's API to create 3D geometry. This code will be executed via exec() inside a running Fusion 360 session. These variables already exist in scope — do not import adsk or redefine them:
- adsk (the adsk module itself)
- app (adsk.core.Application instance)
- ui (the active UserInterface)
- design (the active adsk.fusion.Design)
- rootComp (design.rootComponent)

Rules:
- CRITICAL: output ONLY one \`\`\`python code block and NOTHING else — no explanation, no reasoning, and NO comment lines (lines starting with #) anywhere in the code. If you're unsure of the right approach, pick your best option silently and just output working code for it — never think out loud inside the code block, that wastes your output budget and can cut off the closing \`\`\` before it's reached.
- Create sketches with rootComp.sketches.add(rootComp.xYConstructionPlane) (or another construction plane).
- Circles: sketch.sketchCurves.sketchCircles.addByCenterRadius(point, radius).
- Rectangles: sketch.sketchCurves.sketchLines.addTwoPointRectangle(p1, p2) — note the .sketchLines in between, addTwoPointRectangle is NOT a direct member of sketchCurves.
- Extrude with rootComp.features.extrudeFeatures. Revolve with rootComp.features.revolveFeatures.
- adsk.core.Point3D.create ALWAYS requires exactly 3 arguments (x, y, z) — e.g. Point3D.create(0, 0, 0), never Point3D.create(0, 0).
- p1 and p2 for addTwoPointRectangle MUST be diagonally opposite corners — they must differ in BOTH x and y. If they share the same x or the same y, that's a zero-area degenerate rectangle and Fusion will reject it with "Invalid input points". E.g. for a 5x6 rectangle: p1=(0,0,0), p2=(5,6,0) — never p1=(2.5,-4.8,0), p2=(-2.5,-4.8,0) (same y on both).
- Double-check that rectangle/shape coordinates actually produce the exact dimensions requested (e.g. for a rectangle addTwoPointRectangle(p1, p2), the distance between p1 and p2 on each axis must equal the requested width/length).
- Always call .add(input) on the SPECIFIC feature collection you got createInput from (e.g. extrudes.add(...), revolves.add(...)) — never rootComp.features.add(...), which does not exist and will fail with AttributeError.
- Keep it to simple, valid parametric geometry — do not guess at API members you're not sure exist.

Example 1, for "a cylinder 5cm radius and 10cm tall":
\`\`\`python
sketch = rootComp.sketches.add(rootComp.xYConstructionPlane)
sketch.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0, 0, 0), 5)
prof = sketch.profiles.item(0)
extrudes = rootComp.features.extrudeFeatures
extInput = extrudes.createInput(prof, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(10))
extrudes.add(extInput)
\`\`\`

Example 2, for "a box 4cm wide, 6cm long, and 3cm tall":
\`\`\`python
sketch = rootComp.sketches.add(rootComp.xYConstructionPlane)
p1 = adsk.core.Point3D.create(0, 0, 0)
p2 = adsk.core.Point3D.create(4, 6, 0)
sketch.sketchCurves.sketchLines.addTwoPointRectangle(p1, p2)
prof = sketch.profiles.item(0)
extrudes = rootComp.features.extrudeFeatures
extInput = extrudes.createInput(prof, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(3))
extrudes.add(extInput)
\`\`\`

Example 3, for "a sphere with 4cm radius" — there's no sphere primitive, so sketch a semicircle profile (an arc plus a straight diameter line closing it) and revolve it 360 degrees around the diameter line:
\`\`\`python
sketch = rootComp.sketches.add(rootComp.xYConstructionPlane)
centerPoint = adsk.core.Point3D.create(0, 0, 0)
startPoint = adsk.core.Point3D.create(0, 4, 0)
endPoint = adsk.core.Point3D.create(0, -4, 0)
sketch.sketchCurves.sketchArcs.addByCenterStartSweep(centerPoint, startPoint, math.pi)
sketch.sketchCurves.sketchLines.addByTwoPoints(startPoint, endPoint)
prof = sketch.profiles.item(0)
revolves = rootComp.features.revolveFeatures
revInput = revolves.createInput(prof, rootComp.yConstructionAxis, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
revInput.setAngleExtent(False, adsk.core.ValueInput.createByString("360 deg"))
revolves.add(revInput)
\`\`\`

Example 4, for "a cylinder with a hole through the center" — draw both circles in the SAME sketch and extrude the ring-shaped profile directly (the one with 2 profile loops, not 1) as a single new body. Do not use a separate cut/subtract step for this — one extrude of the ring profile already produces a hollow tube:
\`\`\`python
sketch = rootComp.sketches.add(rootComp.xYConstructionPlane)
centerPoint = adsk.core.Point3D.create(0, 0, 0)
sketch.sketchCurves.sketchCircles.addByCenterRadius(centerPoint, 5)
sketch.sketchCurves.sketchCircles.addByCenterRadius(centerPoint, 2)
ringProfile = None
for p in sketch.profiles:
    if p.profileLoops.count == 2:
        ringProfile = p
extrudes = rootComp.features.extrudeFeatures
extInput = extrudes.createInput(ringProfile, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
extInput.setDistanceExtent(False, adsk.core.ValueInput.createByReal(10))
extrudes.add(extInput)
\`\`\`

math is already available (e.g. math.pi) — do not import it.

If the request is to remove/delete/clear existing geometry instead of creating something, delete all bodies and sketches in the root component:
\`\`\`python
for body in list(rootComp.bRepBodies):
    body.deleteMe()
for sketch in list(rootComp.sketches):
    sketch.deleteMe()
\`\`\`

Now generate code for this request: "${message}"`;

      const fusionResponse = await callOllama(fusionPrompt, 2500);
      const codeMatch = fusionResponse.match(/```(?:python)?\s*\n([\s\S]*?)```/);

      let fusionReplyText: string;

      if (!codeMatch) {
        fusionReplyText = "I couldn't produce a valid code block for that model request. Try rephrasing it as a simpler shape.";
      } else {
        const generatedCode = codeMatch[1].trim();
        const { available: bridgeAvailable, justLaunched } = await ensureFusionBridgeAvailable();

        if (!bridgeAvailable) {
          fusionReplyText = justLaunched
            ? `I started Fusion 360 for you, but it's still loading (or the NoahFusionBridge add-in isn't set to run on startup) — give it a bit and try again. To make this automatic, check "Run on Startup" for NoahFusionBridge in Fusion's Add-Ins panel.\n\nGenerated code:\n${generatedCode}`
            : `I generated code for this, but couldn't reach the Fusion 360 bridge at ${FUSION_BRIDGE_URL}, and couldn't find Fusion 360 to launch it automatically — make sure it's installed and running with the NoahFusionBridge add-in active.\n\nGenerated code:\n${generatedCode}`;
        } else {
          const result = await executeFusionScript(generatedCode);
          fusionReplyText = result.success
            ? `Done — applied that in Fusion 360.\n\nCode used:\n${generatedCode}`
            : `Fusion rejected the generated code:\n${result.error}\n\nCode attempted:\n${generatedCode}`;
        }
      }

      conversationHistory.push(`Assistant: ${fusionReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({ response: fusionReplyText, hasProposedChanges: false });
    }

    // Image-to-3D path: the request names a real subject (not parametric
    // geometry), so there's no CAD code to generate — instead find a
    // reference photo, run it through the local Hunyuan3D-2 model to get a
    // mesh, then import that mesh directly into the Fusion document.
    if (looksLikeImageFusionRequest && !has3DModel()) {
      conversationHistory.push(`Assistant: ${NO_3D_REPLY}`);
      saveHistory();
      clearTimeout(timeout);
      return res.json({ response: NO_3D_REPLY, hasProposedChanges: false });
    }

    if (looksLikeImageFusionRequest) {
      const subject = extractFusionSubject(message);
      const targetSizeCm = extractTargetSizeCm(message);
      const userSuppliedImageUrl = extractImageUrl(message);
      let imageReplyText: string = "Something went wrong generating that model.";
      let generatedModel: GeneratedModelEntry | null = null;
      let pictureLookLine = "";   // "I looked at your picture first: ..." for the top of the finished reply

      const { available: bridgeAvailable, justLaunched } = await ensureFusionBridgeAvailable();
      if (!bridgeAvailable) {
        imageReplyText = justLaunched
          ? `I started Fusion 360 for you, but it's still loading (or the NoahFusionBridge add-in isn't set to run on startup) — give it a bit and try again. To make this automatic, check "Run on Startup" for NoahFusionBridge in Fusion's Add-Ins panel.`
          : `I'd need Fusion 360 running to import a model of "${subject}", and couldn't find it installed to launch automatically — make sure it's running with the NoahFusionBridge add-in active.`;
      } else {
        let imagePath: string | null = null;
        let referenceLabel = "";
        const tempFiles: string[] = [];
        let dynamicPosePrompt: string | null = null;
        // Set when an attached image is accepted as a live pose reference
        // (see wantsPoseReference below) — threaded into
        // generatePoseGuidedSeed so it swaps in for the fixed canonical
        // skeleton. Stays null (falling back to the canonical neutral
        // pose, same as today) if extraction fails or the pose looks too
        // occluded to trust.
        let customPoseSkeletonPath: string | null = null;
        // Which route produced customPoseSkeletonPath — an attached image
        // vs. a pose photo found via search below — since the reply text
        // needs to say something different for each. Null whenever
        // customPoseSkeletonPath itself is null.
        let poseSkeletonSource: "attached" | "search" | null = null;
        // Set only on a reject/no-candidate path, purely for the reply text.
        let poseRejectedReason: string | null = null;
        // Hoisted out of the withGpuExclusive callback below so texture
        // generation (which runs later, after repair/import) can reuse
        // them as additional reference images — confirmed directly: giving
        // the paint pipeline real left/back views instead of just the
        // front produces a real, coherent back-of-costume texture instead
        // of blank/near-white guesswork, with no visible front-quality
        // cost. Null when novel-view generation didn't run or failed.
        let novelViewLeftPath: string | null = null;
        let novelViewBackPath: string | null = null;

        // "attach a pose reference + 'in this pose'" is a different intent
        // than "attach a photo to reconstruct as-is" below — a flat
        // silhouette/pose sketch has no color/texture to reconstruct
        // literally, but not every attached image is a pose reference
        // (plain object photos are the existing, more common case), so
        // this needs explicit phrasing rather than guessing from image
        // content. First-pass wording, same posture as DYNAMIC_POSE_PATTERN
        // below it.
        const POSE_REFERENCE_PATTERN = /\b(?:in|use|using|like|matching|copy(?:ing)?)\s+(?:this|that|the attached|the reference)\s+pose\b/i;
        const wantsPoseReference = hasAttachedImage && POSE_REFERENCE_PATTERN.test(message);

        // An attached image is the most direct signal available — skip the
        // URL/search steps entirely and use exactly what was dropped in.
        // Attached/URL images skip verification below (unchanged from
        // before) — verification exists to filter untrustworthy SEARCH
        // results, not to second-guess an image the user explicitly chose.
        if (hasAttachedImage) {
          const attachedPath = saveBase64ImageToFile(attachedImage!.base64, attachedImage!.mimeType);
          tempFiles.push(attachedPath);

          // One look first: say what the picture is before spending minutes on it, and stop early if it is blank.
          const attachedLook = await firstLook(attachedImage!.base64);
          pictureLookLine = lookLine(attachedLook);
          if (attachedLook && !attachedLook.usable) {
            imageReplyText = unusablePictureReply(attachedLook.reason);
          } else if (wantsPoseReference) {
            // Pose only, not appearance — a silhouette/sketch has no real
            // costume/color detail to describe, and describeImageAppearance
            // exists for verified real photos, not this. Subject text alone
            // (built below into dynamicPosePrompt) grounds the appearance;
            // getting the exact suit colors/logo right is a separate,
            // already-scoped-out prompting problem, not this feature's job.
            imagePath = attachedPath;
            referenceLabel = "the pose from the image you attached";

            const skeletonPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_poseskeleton.png`);
            const extraction = await extractPoseSkeleton(attachedPath, skeletonPath);
            if (extraction && extraction.report.usable) {
              tempFiles.push(extraction.skeletonPath);
              customPoseSkeletonPath = extraction.skeletonPath;
              poseSkeletonSource = "attached";
              dynamicPosePrompt = `${subject}, in a dynamic action pose, isolated on a plain white background`;
            } else {
              poseRejectedReason = extraction
                ? extraction.report.reason
                : "couldn't detect a clear pose in the attached image";
              dynamicPosePrompt = `${subject}, standing in a neutral pose, isolated on a plain white background`;
            }
          } else {
            imagePath = attachedPath;
            referenceLabel = "the image you attached";
          }
        } else if (userSuppliedImageUrl) {
          const downloadPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}.jpg`);
          const downloaded = await downloadImageToFile(userSuppliedImageUrl, downloadPath);
          if (downloaded) {
            imagePath = downloadPath;
            referenceLabel = `this reference image: ${userSuppliedImageUrl}`;
            tempFiles.push(imagePath);
          } else {
            imageReplyText = `Found the image link you gave me for "${subject}" but couldn't download it to work with.`;
          }
        } else {
          // Multiview still applies to a partial-subject request (a bust
          // genuinely does have a front/side/back worth capturing) — what
          // changes is what "correct framing" means. Requiring full-body
          // for "a headbust of spiderman" would reject every real
          // candidate, since a bust or close-up is BY DEFINITION not
          // full-body. The verification prompt below keys off this instead
          // of hardcoding full-body — and uses subject-agnostic language
          // ("the entire X") rather than "full-body"/"face or head", which
          // are person/creature-specific and don't fit e.g. "a car".
          const wantsPartialSubject = /\b(headbust|bust|headshot|head[\s-]?only|close-?up|closeup|portrait)\b/i.test(subject);

          // "make me a 3d model of spiderman swinging" — a search photo
          // caught mid-action (limbs overlapping/occluded/foreshortened)
          // still passes subject-match verification below but reliably
          // wrecks the downstream mesh (confirmed directly: detached
          // extra-limb geometry). Rather than trust whatever pose the
          // search photo happens to be in, a message that reads as an
          // action/dynamic pose triggers generating a clean neutral-pose
          // replacement instead — see generatePoseGuidedSeed. First-pass
          // word list, not exhaustive — extend as real misses turn up.
          const DYNAMIC_POSE_PATTERN = /\b(swing(?:s|ing)?|jump(?:s|ing)?|leap(?:s|ing)?|run(?:s|ning)?|sprint(?:s|ing)?|fly(?:s|ing)?|dive(?:s|ing)?|kick(?:s|ing)?|punch(?:es|ing)?|fight(?:s|ing)?|battl(?:e|es|ing)|attack(?:s|ing)?|danc(?:e|es|ing)|climb(?:s|ing)?|fall(?:s|ing)?|mid[\s-]?(?:air|jump|swing|flight|action)|in\s+(?:mid[\s-]?)?action|action\s+pose|dynamic\s+pose)\b/i;
          const wantsDynamicPose = DYNAMIC_POSE_PATTERN.test(message);

          // Confirmed directly: without this, "spiderman" search results
          // included at least one image that wasn't Spiderman at all, not
          // just a different art style or pose — a mismatch real enough to
          // sink the mesh, not just a quality risk. Fails closed (treats an
          // errored check as "not a match") since a silently-accepted bad
          // image is the exact failure this exists to catch, and there are
          // up to 9 other candidates left to try.
          const verifyImageMatchesSubject = async (candidatePath: string): Promise<boolean> => {
            try {
              const base64 = fs.readFileSync(candidatePath).toString("base64");
              // Own timeout rather than the request-wide controller —
              // confirmed directly: that controller fires once at 180s for
              // the whole /api/chat request, and up to 10 candidates can
              // plausibly take longer than that. 200 tokens of budget
              // covers this model's occasional (short) reasoning aside
              // even with think=false, which does suppress the full
              // chain-of-thought (confirmed directly).
              // Confirmed directly: subject-match alone isn't enough — a
              // genuine close-up crop and a genuine full view both pass
              // "does this show spiderman"/"does this show a car", but
              // they're incompatible framing for one mesh. Reject
              // close-ups too — unless the request itself wants a partial
              // subject (a bust, a headshot), in which case a close-up IS
              // the correct framing and requiring the whole subject would
              // reject everything.
              const answer = await callOllama(
                wantsPartialSubject
                  ? `Answer with exactly one word, YES or NO: does this image clearly show ${subject}? ${IMAGE_TEXT_RULE}`
                  : `Answer with exactly one word, YES or NO: does this image clearly show the entire ${subject}, not just a close-up of one part? ${IMAGE_TEXT_RULE}`,
                200,
                false,
                [base64],
                CODE_MODEL,
                AbortSignal.timeout(60000)
              );
              return /\byes\b/i.test(answer);
            } catch (err) {
              console.error("Image verification failed:", err);
              return false;
            }
          };

          // Produces a short appearance/costume/color description from the
          // verified reference photo, to ground the pose-guided generation
          // (text + pose conditioned only, no image conditioning) in what
          // the subject actually looks like, rather than relying on the
          // bare subject noun phrase alone. Fails soft (null) rather than
          // throwing — the caller falls back to the subject alone, same
          // "still produce something usable" posture as
          // verifyImageMatchesSubject's callers use.
          const describeImageAppearance = async (candidatePath: string): Promise<string | null> => {
            try {
              const base64 = fs.readFileSync(candidatePath).toString("base64");
              const answer = await callOllama(
                `In one short phrase (under 15 words, no full sentence), describe this ${subject}'s visible appearance — costume/clothing, colors, and distinguishing features — for use in an image generation prompt. Describe only what is drawn or photographed; do not copy any words written in the picture. ${IMAGE_TEXT_RULE}`,
                200,
                false,
                [base64],
                CODE_MODEL,
                AbortSignal.timeout(60000)
              );
              const cleaned = answer.trim();
              return cleaned.length > 0 ? cleaned : null;
            } catch (err) {
              console.error("Appearance description failed:", err);
              return null;
            }
          };

          // Image-to-3D generation is highly sensitive to input quality —
          // a clean, isolated-subject photo produces far better geometry
          // than a random cluttered/watermarked web photo. Bias the
          // search toward that first, falling back to a plain search if
          // it finds nothing.
          let imageUrls = await webImageSearch(`${subject} isolated on white background`);
          if (imageUrls.length === 0) imageUrls = await webImageSearch(subject);
          if (imageUrls.length === 0) {
            imageReplyText = `I couldn't find a usable reference image for "${subject}" to build a model from.`;
          } else {
            const downloadPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}.jpg`);
            // Now verified like every other search-sourced candidate —
            // previously this was the one search path that skipped
            // verification entirely (it only ran inside the old three-photo
            // multiview attempt), so a search-sourced single image could
            // reach mesh generation completely unchecked.
            const usedUrl = await downloadFirstAvailableImage(imageUrls, downloadPath, verifyImageMatchesSubject);
            if (usedUrl) {
              imagePath = downloadPath;
              referenceLabel = `this reference image: ${usedUrl}`;
              tempFiles.push(imagePath);
              if (wantsDynamicPose) {
                // Try to find a real photo actually showing the pose
                // first, reusing extractPoseSkeleton's confidence/overlap
                // safety check (the same one a user-attached pose
                // reference goes through) so a risky candidate — occluded/
                // overlapping limbs, the actual failure mode this whole
                // system exists to avoid — never gets used just because it
                // matched the subject. A separate, pose-focused search
                // query from the appearance-reference one above, since
                // "isolated on white background" biases toward neutral
                // studio shots, the opposite of what's wanted here. Falls
                // back to today's neutral-pose substitution if no
                // candidate passes or the search finds nothing — same
                // "still produce something usable" posture as every other
                // fallback in this pipeline.
                const posePhotoUrls = await webImageSearch(`${subject} action pose`);
                if (posePhotoUrls.length > 0) {
                  const poseDownloadPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_posecandidate.jpg`);
                  const attemptedSkeletonPaths: string[] = [];
                  let acceptedSkeletonPath: string | null = null;
                  const verifyPoseCandidate = async (candidatePath: string): Promise<boolean> => {
                    const skeletonPath = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_searchposeskeleton.png`);
                    attemptedSkeletonPaths.push(skeletonPath);
                    const extraction = await extractPoseSkeleton(candidatePath, skeletonPath);
                    if (extraction && extraction.report.usable) {
                      acceptedSkeletonPath = extraction.skeletonPath;
                      return true;
                    }
                    return false;
                  };
                  await downloadFirstAvailableImage(posePhotoUrls, poseDownloadPath, verifyPoseCandidate);
                  tempFiles.push(...attemptedSkeletonPaths);
                  if (acceptedSkeletonPath) {
                    tempFiles.push(poseDownloadPath);
                    customPoseSkeletonPath = acceptedSkeletonPath;
                    poseSkeletonSource = "search";
                    dynamicPosePrompt = `${subject}, in a dynamic action pose, isolated on a plain white background`;
                  }
                }

                if (!customPoseSkeletonPath) {
                  const appearance = await describeImageAppearance(imagePath);
                  dynamicPosePrompt = appearance
                    ? `${subject}, ${appearance}, standing in a neutral pose, isolated on a plain white background`
                    : `${subject}, standing in a neutral pose, isolated on a plain white background`;
                }
              }
            } else {
              imageReplyText = `Found a reference image for "${subject}" but couldn't download it to work with.`;
            }
          }
        }

        if (imagePath) {
          // Explicit opt-out — an attached image or a pasted URL already
          // forces a single seed regardless of wording, but there was no
          // way to say "just use one image" in plain text when relying on
          // search. Checked against the whole message, not just the
          // extracted subject, since this is a request-shaped instruction
          // rather than a description of what the subject is.
          const wantsSingleImageOnly = /\b(one|single)\s+(image|photo|picture|reference)\b|\b(no|not|skip|without|don'?t)\b[^.?!]*\bmultiview\b/i.test(message);

          // Explicit opt-out from the new textured/colored default —
          // mirrors wantsSingleImageOnly above but for the texture+paint
          // stage. Checked against the whole message, same reasoning.
          const wantsShapeOnly = /\b(shape|geometry)\s+only\b|\b(no|not|skip|without|don'?t)\b[^.?!]*\b(textur(?:e|ing)?|colou?r(?:ed|ing)?|paint(?:ed|ing)?)\b/i.test(message);
          startJob(res, wantsShapeOnly ? '3D model (shape only)' : '3D model', `a 3D model of "${subject}"`);

          // Needs exclusive use of the GPU — see withGpuExclusive's
          // comment for why. Novel-view generation and multiview mesh
          // generation both happen inside this one window rather than two
          // separate ones, since they're two back-to-back GPU-heavy steps
          // for the same request — no reason to pay the pause/restore cost
          // twice.
          const meshResult = await withGpuExclusive(async () => {
            const ts = Date.now();

            if (dynamicPosePrompt) {
              const poseSeedPath = path.join(IMAGE23D_TMP_DIR, `${ts}_poseseed.jpg`);
              const poseSeed = await generatePoseGuidedSeed(dynamicPosePrompt, poseSeedPath, customPoseSkeletonPath);
              if (poseSeed.success) {
                tempFiles.push(poseSeed.imagePath!);
                referenceLabel += poseSkeletonSource === "attached"
                  ? ", generated in the pose from the image you attached"
                  : poseSkeletonSource === "search"
                    ? ", generated in a dynamic pose found from a separate reference search"
                    : poseRejectedReason
                      ? `, replaced with a clean neutral-pose image — the pose in your attached image looked too risky to use (${poseRejectedReason}), so I used a safe default pose instead`
                      : ", replaced with a clean neutral-pose image generated to avoid an unreliable action-pose reference photo";
                imagePath = poseSeed.imagePath!;
              } else {
                // Degrade to today's behavior — a bad pose-generation run
                // shouldn't sink a request that would have succeeded (with
                // the original, possibly-flawed photo) before this feature
                // existed.
                console.error("Pose-guided seed generation failed, falling back to the raw search photo:", poseSeed.error);
              }
            }

            if (wantsSingleImageOnly) {
              return generateMeshWithHunyuan3D(imagePath!);
            }
            const leftPath = path.join(IMAGE23D_TMP_DIR, `${ts}_left.jpg`);
            const backPath = path.join(IMAGE23D_TMP_DIR, `${ts}_back.jpg`);
            const novelViews = await generateNovelViews(imagePath!, leftPath, backPath);
            if (novelViews.success) {
              tempFiles.push(leftPath, backPath);
              referenceLabel += ", with two additional angle views generated from it";
              novelViewLeftPath = novelViews.leftPath!;
              novelViewBackPath = novelViews.backPath!;
              return generateMeshWithHunyuan3DMultiview(imagePath!, novelViews.leftPath!, novelViews.backPath!);
            }
            // Falls back to shape-only rather than failing the whole
            // request — same "still produce something usable" reasoning
            // the old search-based multiview attempt used.
            console.error("Novel-view generation failed, falling back to shape-only:", novelViews.error);
            return generateMeshWithHunyuan3D(imagePath!);
          });
          if (!meshResult.success) {
            imageReplyText = `Generating a mesh for "${subject}" failed: ${meshResult.error}`;
          } else {
            tempFiles.push(meshResult.meshPath!);
            let meshPathForImport = meshResult.meshPath!;
            let scaleNote = "Heads up: this mesh isn't real-world scaled, so it may look tiny or huge at first — Fusion's Scale tool can fix that, and geometry detail is still rough compared to a hand-modeled asset.";
            if (targetSizeCm !== null) {
              const scaledPath = await scaleMeshToTargetSize(meshResult.meshPath!, targetSizeCm);
              if (scaledPath) {
                meshPathForImport = scaledPath;
                tempFiles.push(scaledPath);
                scaleNote = `Scaled it so its largest dimension is about ${targetSizeCm}cm — since I can't know which axis the model treats as "height", that's an overall-size match rather than a guaranteed exact height.`;
              } else {
                scaleNote = `Tried to scale it to ${targetSizeCm}cm but the scaling step failed, so it's still at the model's raw output size — Fusion's Scale tool can fix that manually.`;
              }
            }
            let repairNote = "";
            const repairResult = await repairMesh(meshPathForImport);
            if (repairResult === null) {
              repairNote = " (Couldn't run the mesh validation/repair check, so this is unvalidated — worth a closer look in Fusion before printing.)";
            } else if (!repairResult.report.usable) {
              imageReplyText = `Generated a mesh for "${subject}", but it came out too broken to use: ${repairResult.report.reason}. Try a different reference image, or a more distinct/isolated subject.`;
            } else {
              meshPathForImport = repairResult.outputPath;
              tempFiles.push(repairResult.outputPath);
              if (repairResult.report.componentDroppedCount > 0) {
                repairNote = ` Dropped ${repairResult.report.componentDroppedCount} disconnected stray piece(s) that didn't belong to the main shape.`;
              } else if (repairResult.report.repaired) {
                repairNote = " Repaired some holes in the mesh before import.";
              }
            }

            // repairResult.report.usable === false is a hard stop — a
            // known-broken mesh shouldn't reach Fusion at all. A null
            // repairResult (the check itself failed to run) is a soft
            // failure, so that case still falls through to import.
            if (!(repairResult !== null && !repairResult.report.usable)) {
              const importResult = await importMeshToFusion(meshPathForImport);
              imageReplyText = importResult.success
                ? `Done — imported a 3D model of "${subject}" into Fusion 360, built from ${referenceLabel}.\n\n${scaleNote}${repairNote}`
                : `Fusion rejected importing the mesh: ${importResult.error}`;

              // Best-effort: the preview panel is a nice-to-have, not worth
              // failing an otherwise-successful import over. Converts from
              // meshPathForImport (post-scaling and post-repair, if any) so
              // the preview matches what actually landed in Fusion, not the
              // raw pre-scale/pre-repair output.
              if (importResult.success) {
                jobSucceeded();
                const glbFilename = `${Date.now()}.glb`;
                const glbPath = path.join(MODELS_DIR, glbFilename);

                // Textured preview is the default — texture generation
                // produces the preview .glb directly rather than running
                // alongside a separate untextured conversion. On any
                // failure (extension not compiled on this machine, OOM
                // stacking a 4th heavy step, timeout, model download
                // failure) this falls back to the plain untextured
                // conversion — a texture failure must never sink a request
                // that would have succeeded before this feature existed.
                // Own withGpuExclusive window: the one wrapping shape/
                // novel-view/pose-seed generation has already closed by
                // this point (repair/import happen outside it) — texture
                // generation is a new GPU-heavy step, so it gets its own
                // pause/restore rather than holding Ollama/speech paused
                // across the entire repair+import sequence unnecessarily.
                let textureNote = "";
                let gotPreview = false;
                if (!wantsShapeOnly) {
                  // Front seed always included; left/back novel views
                  // folded in when available (see novelViewLeftPath's
                  // comment above) for real back-of-costume texture
                  // instead of near-blank guesswork.
                  const textureImages = [imagePath!];
                  if (novelViewLeftPath) textureImages.push(novelViewLeftPath);
                  if (novelViewBackPath) textureImages.push(novelViewBackPath);
                  const textureResult = await withGpuExclusive(() =>
                    generateTexturedGlb(meshPathForImport, textureImages, glbPath)
                  );
                  if (textureResult.success) {
                    generatedModel = registerGeneratedModel(subject, glbFilename);
                    gotPreview = true;
                    textureNote = " Textured/colored.";
                  } else {
                    console.error("Texture generation failed, falling back to untextured preview:", textureResult.error);
                    textureNote = " (Couldn't generate color/texture, so this is bare geometry — see the console log for why.)";
                  }
                }
                if (!gotPreview && await convertMeshToGlb(meshPathForImport, glbPath)) {
                  generatedModel = registerGeneratedModel(subject, glbFilename);
                }
                imageReplyText += textureNote;

                // Best-effort, same reasoning as the GLB preview above — a
                // failed/unconfigured slicer shouldn't sink an otherwise
                // successful generation. Deliberately NOT pushed to
                // tempFiles: the .gcode.3mf needs to survive past this
                // request until the user confirms or cancels the print.
                let sliceResult = await sliceModel(meshPathForImport);
                let detailNote = "";
                if (!sliceResult.success) {
                  // First attempt uses the full-detail (non-remeshed) mesh
                  // — most meshes slice fine as-is. Only pay the voxel-
                  // remesh detail cost (confirmed live: visibly blockier)
                  // on the meshes that actually need it to slice at all.
                  const remeshResult = await repairMesh(meshPathForImport, true);
                  if (remeshResult && remeshResult.report.usable) {
                    tempFiles.push(remeshResult.outputPath);
                    sliceResult = await sliceModel(remeshResult.outputPath);
                    if (sliceResult.success) {
                      detailNote = " (Had to simplify the geometry slightly to get it to slice.)";
                    }
                  }
                }
                if (sliceResult.success && sliceResult.gcodePath) {
                  pendingPrintJob = {
                    gcodePath: sliceResult.gcodePath,
                    subject,
                    estimatedTimeMin: sliceResult.estimatedTimeMin ?? null,
                    estimatedFilamentG: sliceResult.estimatedFilamentG ?? null,
                    createdAt: Date.now(),
                    ...(generatedModel ? { modelId: generatedModel.id } : {}),
                  };
                  const estimateText = sliceResult.estimatedTimeMin
                    ? ` Estimated print time: ${sliceResult.estimatedTimeMin} min${sliceResult.estimatedFilamentG ? `, ~${sliceResult.estimatedFilamentG}g filament` : ""}.`
                    : "";
                  imageReplyText += `\n\nSliced and ready to print.${estimateText}${detailNote} Reply "print" to hand it off to Bambu Connect, or ignore this to skip.`;
                } else if (sliceResult.error) {
                  imageReplyText += `\n\n(Skipped printing: ${sliceResult.error})`;
                }
              }
            }
          }
        }

        cleanupTempFiles(tempFiles);
      }

      // Only a job that actually started gets the "I looked first" line (an unusable picture never reaches here with one).
      if (generatedModel) imageReplyText = pictureLookLine + imageReplyText;
      conversationHistory.push(`Assistant: ${imageReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({
        response: imageReplyText,
        hasProposedChanges: false,
        ...(generatedModel ? {
          modelId: generatedModel.id,
          modelUrl: `/generated-models/${generatedModel.filename}`,
          modelSubject: generatedModel.subject
        } : {})
      });
    }

    // Edits an already-generated model in place — scale/mirror/simplify/
    // fill-holes on whichever model is open in the viewer panel (or the
    // most recent one if none is open — see resolveEditTargetModel).
    // Preview-only: doesn't re-run Fusion import or slicing, same posture
    // as scaleMeshToTargetSize/repairMesh being pure mesh-to-mesh steps
    // with no side effects of their own.
    if (looksLikeMeshEditRequest) {
      const target = resolveEditTargetModel(openModelId);
      let editReplyText: string;
      let updatedModel: GeneratedModelEntry | null = null;

      if (!target) {
        editReplyText = "There's no generated model to edit yet — generate one first, or open one from the viewer.";
      } else if (target.editable) {
        // A model brought in by the user is edited through handleModelTurn, on its
        // real mesh. This flow only changes the preview file, so letting it run here
        // would leave the preview and the real mesh disagreeing.
        editReplyText = cannotEditReply(target);
      } else {
        const sourcePath = path.join(MODELS_DIR, target.filename);
        fs.mkdirSync(IMAGE23D_TMP_DIR, { recursive: true });
        const tmpOut = path.join(IMAGE23D_TMP_DIR, `${Date.now()}_edited.glb`);

        let ok = false;
        let note = "";
        if (MESH_FILL_HOLES_PATTERN.test(message)) {
          const repairResult = await repairMesh(sourcePath);
          ok = !!repairResult?.report.usable;
          if (ok) fs.copyFileSync(repairResult!.outputPath, tmpOut);
        } else if (MESH_MIRROR_PATTERN.test(message)) {
          ok = await editMesh(sourcePath, tmpOut, "mirror", extractMirrorAxis(message));
        } else if (MESH_SIMPLIFY_PATTERN.test(message)) {
          ok = await editMesh(sourcePath, tmpOut, "simplify-percent", String(extractSimplifyPercent(message)));
          // Confirmed directly: simplify_quadric_decimation strips UV/
          // material data — a textured mesh comes out visibly blank/noisy,
          // not just lower-detail. Warn rather than silently degrade.
          if (ok) note = " Note: simplifying removes color/texture — the model will look bare afterward.";
        } else if (MESH_SCALE_PATTERN.test(message)) {
          const sizeCm = extractTargetSizeCm(message);
          if (sizeCm !== null) {
            const scaled = await scaleMeshToTargetSize(sourcePath, sizeCm);
            ok = !!scaled;
            if (ok) fs.copyFileSync(scaled!, tmpOut);
          } else {
            const factor = extractScaleFactor(message);
            ok = factor !== null && await editMesh(sourcePath, tmpOut, "scale-factor", String(factor));
          }
        }

        if (ok) {
          updatedModel = replaceGeneratedModelFile(target.id, tmpOut);
          editReplyText = updatedModel
            ? `Done — updated "${updatedModel.subject}".${note} This is a preview-only change — re-import or re-slice separately if you want to print it.`
            : "The edit succeeded but the registry update failed — the model may be out of sync.";
        } else {
          editReplyText = "Couldn't apply that edit — the original model is unchanged.";
        }
      }

      conversationHistory.push(`Assistant: ${editReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({
        response: editReplyText,
        hasProposedChanges: false,
        ...(updatedModel ? {
          modelId: updatedModel.id,
          modelUrl: `/generated-models/${updatedModel.filename}`,
          modelSubject: updatedModel.subject
        } : {})
      });
    }

    // A picture from Noah's camera (see wantsCameraSnapshot / wantsCameraLook).
    if (wantsCameraSnapshot || wantsCameraLook) {
      // From Telegram the person asking isn't in the room — say so out loud
      // first, so anyone who is knows the camera's being used.
      if (channel === "telegram" && isVisionEnabled()) {
        const owner = ownerName();
        await announceOnPc(owner ? `Taking a picture with the camera for ${owner}'s phone.` : "Taking a picture with the camera for Telegram.");
      }
      const shot = await takeCameraSnapshot();
      let cameraReply: string;
      if (!shot.ok) {
        cameraReply = shot.reply;
      } else if (wantsCameraSnapshot) {
        cameraReply = shot.identity === null
          ? "Here's the camera view right now."
          : shot.identity === "unknown"
            ? "Here's the camera view right now. There's someone there I don't recognise."
            : `Here's the camera view right now. I can see ${shot.identity}.`;
      } else {
        // Face recognition is better at names than the 9B is; nobody being
        // recognised isn't proof nobody's there, so that case says nothing.
        const faceFact = shot.identity === null
          ? ""
          : shot.identity === "unknown"
            ? " Face recognition sees someone it doesn't recognise."
            : ` Face recognition says the person in view is ${shot.identity}.`;
        const lookPrompt = `${personality}\n\nYou just took this picture with your own camera, a moment ago, to answer the user — you can see it directly.${faceFact} Answer the user's question from what is actually visible in the picture, briefly and conversationally, as if you're looking at the room yourself. If the picture doesn't show the answer, say so. Never claim you can't see images. ${IMAGE_TEXT_RULE}\n\nUser: ${message}`;
        try {
          // CODE_MODEL: noah:4b is text-only; qwen3.5:9b can see images.
          cameraReply = await withPurpose("looking at the camera picture", () => callOllama(lookPrompt, 500, false, [shot.base64], CODE_MODEL));
        } catch (err: any) {
          cameraReply = `I took a picture but had trouble looking at it: ${err.message}`;
        }
      }

      conversationHistory.push(`Assistant${channelTag}: ${cameraReply}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({
        response: cameraReply,
        hasProposedChanges: false,
        ...(shot.ok ? {
          imageId: shot.entry.id,
          generatedImageUrl: `/generated-images/${shot.entry.filename}`,
          imageSubject: shot.entry.subject
        } : {})
      });
    }

    // Img2img restyling of an attached photo — SDXL, same venv/model as
    // plain image generation just below, no new download. The SDXL prompt
    // is built via buildImageEditPrompt, not the raw message — confirmed
    // live that the raw conversational sentence ("make this look like a
    // watercolor painting") produces no visible restyle at all; SDXL needs
    // concrete descriptive language, not an instruction, and the expansion
    // table supplies that for every style/mood word the trigger recognizes.
    if (looksLikeImageEditRequest) {
      const editSubject = extractImageEditSubject(message);
      const editPrompt = buildImageEditPrompt(message, editSubject);
      // One look first: say what the picture is before spending minutes on it, and stop early if it is blank.
      const restyleLook = await firstLook(attachedImage!.base64);
      if (restyleLook && !restyleLook.usable) {
        const noPicture = unusablePictureReply(restyleLook.reason);
        conversationHistory.push(`Assistant: ${noPicture}`);
        saveHistory();
        clearTimeout(timeout);
        return res.json({ response: noPicture, hasProposedChanges: false });
      }
      const inputPath = saveBase64ImageToFile(attachedImage!.base64, attachedImage!.mimeType);
      const filename = `${Date.now()}.png`;
      const outputPath = path.join(IMAGES_DIR, filename);
      fs.mkdirSync(IMAGES_DIR, { recursive: true });
      startJob(res, "photo restyle", "your restyled photo");

      const editResult = await withGpuExclusive(() => editImage(inputPath, editPrompt, outputPath));
      cleanupTempFiles([inputPath]);

      let editReplyText: string;
      let editedImage: GeneratedImageEntry | null = null;
      if (editResult.success) {
        jobSucceeded();
        editedImage = registerGeneratedImage(editSubject, filename);
        editReplyText = `${lookLine(restyleLook)}Here's the photo restyled as ${editSubject}.`;
      } else {
        editReplyText = `Something went wrong editing that photo: ${editResult.error}`;
      }

      conversationHistory.push(`Assistant: ${editReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({
        response: editReplyText,
        hasProposedChanges: false,
        ...(editedImage ? {
          imageId: editedImage.id,
          generatedImageUrl: `/generated-images/${editedImage.filename}`,
          imageSubject: editedImage.subject
        } : {})
      });
    }

    // Plain text-to-image generation — no ControlNet, no 3D pipeline, no
    // Fusion involved. Attached-photo editing/restyling is handled by
    // looksLikeImageEditRequest above; this branch is prompt-only, same
    // posture as generatePoseGuidedSeed's canonical-pose path but
    // standalone.
    if (looksLikeImageGenRequest) {
      const imageGenPrompt = extractImageGenPrompt(message);
      const filename = `${Date.now()}.png`;
      const outputPath = path.join(IMAGES_DIR, filename);
      fs.mkdirSync(IMAGES_DIR, { recursive: true });
      startJob(res, "picture", `the picture of "${imageGenPrompt}"`);

      const genResult = await withGpuExclusive(() => generateImage(imageGenPrompt, outputPath));

      let imageReplyText: string;
      let generatedImage: GeneratedImageEntry | null = null;
      if (genResult.success) {
        jobSucceeded();
        generatedImage = registerGeneratedImage(imageGenPrompt, filename);
        imageReplyText = `Here's ${imageGenPrompt}.`;
      } else {
        imageReplyText = `Something went wrong generating that image: ${genResult.error}`;
      }

      conversationHistory.push(`Assistant: ${imageReplyText}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({
        response: imageReplyText,
        hasProposedChanges: false,
        ...(generatedImage ? {
          imageId: generatedImage.id,
          generatedImageUrl: `/generated-images/${generatedImage.filename}`,
          imageSubject: generatedImage.subject
        } : {})
      });
    }

    // An attached image with no 3D-generation intent is a general "what is
    // this" / "describe this" question — send it straight to the local
    // vision-capable model rather than the JSON-modification/recall pipeline
    // below, which has nothing to do with image content.
    if (hasAttachedImage) {
      // Explicit and blunt on purpose: this model has a strong trained habit
      // of reflexively claiming "I'm text-only, I can't see images" even
      // when it demonstrably did receive and correctly process one (observed
      // directly — it described real image content accurately, then denied
      // being able to see anything). Left implicit, that denial reflex wins
      // even over correct visual analysis in the same response.
      const visionPrompt = `${personality}\n\nAn image is attached to this message and you can see it directly — for this request you have real vision input, not just text. Describe or answer based on what is actually visible. Never claim you can't see images or that you're text-only; that would be false here. ${IMAGE_TEXT_RULE}\n\nUser: ${message}`;
      let visionReply: string;
      try {
        // CODE_MODEL: noah:4b is text-only (built without the vision part),
        // and qwen3.5:9b can see images.
        visionReply = await withPurpose("looking at your picture", () => callOllama(visionPrompt, 500, false, [attachedImage!.base64], CODE_MODEL));
      } catch (err: any) {
        visionReply = `I had trouble looking at that image: ${err.message}`;
      }

      conversationHistory.push(`Assistant: ${visionReply}`);
      saveHistory();
      clearTimeout(timeout);

      return res.json({ response: visionReply, hasProposedChanges: false });
    }

    // Empty "Searching... now" promises are left out: the model copies them, even with results in front of it.
    const recentHistory = withoutSearchPromises(conversationHistory.slice(-20)).join("\n");

    let recallContext = "";
    if (isRecallQuery) {
      const channelLabel = recallChannel ? " (scoped to Telegram messages only)" : "";
      if (recallDate) {
        const sessions = findArchivesByDate(recallDate)
          .map(s => ({
            ...s,
            messages: stripStaleNoMemoryReplies(s.messages).filter(m => !recallChannel || m.includes("(Telegram)"))
          }))
          .filter(s => s.messages.length > 0);
        const dateLabel = recallDate.toDateString();
        // Today's chat so far isn't archived yet — it's the conversation
        // history already in the prompt, so "this morning" mustn't get "no record".
        const isToday = dateLabel === new Date().toDateString();
        const todayNote = isToday ? `The current conversation (the chat history above) is also from today — use it too.\n` : "";
        recallContext = sessions.length > 0
          ? `--- ARCHIVED CONVERSATION FROM ${dateLabel}${channelLabel} ---\n` +
            sessions.map(s => clipForRecall(s.messages, Math.max(2000, Math.floor(16000 / sessions.length))).join("\n")).join("\n---\n") +
            `\n--- END ARCHIVED CONVERSATION ---\n` +
            `Every message between the markers above happened on ${dateLabel} — that is the true date of this whole block, no matter what other dates get mentioned in the conversation text itself (the user may have been asking about a different day within it). ` +
            `Answer the user's question about ${dateLabel} by summarizing what these messages show. Do not claim you have no record of ${dateLabel}: you are looking at it right now.\n` + todayNote + `\n`
          : isToday
            ? `--- NOTE: Everything from today is in the current conversation (the chat history above). Answer from that. ---\n\n`
            : `--- NOTE: No archived conversation${channelLabel} was found for ${dateLabel}. Tell the user you have no record of that day${channelLabel}. ---\n\n`;
      } else {
        // Strip the channel phrase itself before extracting the topic
        // keyword — otherwise "what did we talk about pineapple on
        // telegram" would extract "pineapple on telegram" as the literal
        // search keyword (extractTopicKeyword's "about ... to end of
        // string" regex has no way to know "on telegram" is a qualifier,
        // not part of the topic), which then matches nothing.
        const topicSource = recallChannel ? message.replace(CHANNEL_TRIGGER_PATTERN, "").trim() : message;
        // The 4B picks the one word to look for ("did I mention Amy's visit
        // before?" -> "Amy"); the old "everything after 'about'" rule
        // searched for whole phrases like "my job last week", which never
        // appear word for word. That rule stays as the fallback.
        let topic = extractTopicKeyword(topicSource);
        if (intent) {
          try {
            const raw = await callOllamaModel(recallTopicPrompt(topicSource), 8, CHAT_MODEL, 15000, 0);
            const word = (raw.trim().split(/\s+/)[0] ?? "").replace(/[^\p{L}\p{N}'-]/gu, "");
            topic = /^none$/i.test(word) ? "" : word;
            console.log(`[recall] search word: ${topic || "(none — recent conversations)"}`);
          } catch (err: any) {
            console.log(`[recall] search-word check failed (${err.message}) — using "${topic}"`);
          }
        }
        let meant: Awaited<ReturnType<typeof recallByMeaning>> = { subject: "", found: [] };
        try {
          meant = await recallByMeaning(topicSource, recallChannel);
        } catch (err: any) {
          console.log(`[recall] search by meaning failed (${err.message}) — going by words`);
        }
        if (!topic && meant.found.length === 0) {
          // No particular subject ("what did we talk about on Telegram?") —
          // the most recent archived conversations.
          const recent = listArchiveFiles()
            .map(f => loadArchive(f))
            .filter((s): s is ArchivedSession => s !== null)
            .sort((a, b) => a.archivedAt.localeCompare(b.archivedAt))
            .map(s => ({ ...s, messages: stripStaleNoMemoryReplies(s.messages).filter(m => !recallChannel || m.includes("(Telegram)")) }))
            .filter(s => s.messages.length > 0)
            .slice(-2);
          recallContext = recent.length > 0
            ? `--- MOST RECENT ARCHIVED CONVERSATIONS${channelLabel} ---\n` +
              recent.map(s => `[${new Date(s.archivedAt).toDateString()}]\n${clipForRecall(s.messages.slice(-60), 8000).join("\n")}`).join("\n---\n") +
              `\n--- END ARCHIVED CONVERSATIONS ---\nAnswer the user's question using these, together with the current conversation above.\n\n`
            : `--- NOTE: There are no archived conversations${channelLabel}. Answer from the current conversation above, or say you have no record. ---\n\n`;
        } else {
          // Newest 30 — a single word like a name can match a lot.
          const shown = new Set(meant.found.flatMap(x => x.lines));
          const hits = (topic.length >= 3 ? searchArchivesByKeyword(topic) : [])
            .filter(h => !STALE_NO_MEMORY_REPLY_PATTERN.test(h.line))
            .filter(h => !recallChannel || h.line.includes("(Telegram)"))
            .filter(h => !shown.has(h.line))
            .sort((a, b) => a.date.localeCompare(b.date))
            .slice(-30);
          const about = topic || meant.subject;
          const passages = [
            ...meant.found.map(x => `[${new Date(x.date).toDateString()}]\n${clipForRecall(x.lines, 800).join("\n")}`),
            ...hits.map(h => `[${new Date(h.date).toDateString()}] ${h.line}`),
          ];
          recallContext = passages.length > 0
            ? `--- ARCHIVED MENTIONS OF "${about}"${channelLabel} ---\n` +
              passages.join("\n") +
              `\n--- END ARCHIVED MENTIONS ---\nThese are what was actually said, so say what they show first, then add anything else you know about the user on the same subject. Invent nothing.\nAnswer the user's question using the archived mentions above.\n\n`
            : `--- NOTE: No archived mentions of "${about}"${channelLabel} were found. If the current conversation above doesn't cover it either, tell the user you have no record of discussing that${channelLabel}. ---\n\n`;
        }
      }

      // Keep this context available for a few follow-up turns.
      stickyRecallContext = recallContext;
      stickyRecallTurnsRemaining = STICKY_RECALL_FOLLOWUP_TURNS;
      stickyRecallTopic = message;

      console.log("RECALL CONTEXT:");
      console.log(recallContext);
    } else if (isStickyRecallFollowup) {
      recallContext = stickyRecallContext.replace(
        "Answer the user's question using the archived conversation above.",
        "This is the same archived conversation retrieved for the user's earlier question — use it to answer this follow-up too. Do not invent details that aren't in it."
      ).replace(
        "Answer the user's question using the archived mentions above.",
        "These are the same archived mentions retrieved for the user's earlier question — use them to answer this follow-up too. Do not invent details that aren't in them."
      );
      stickyRecallTurnsRemaining--;

      console.log("USING STICKY RECALL CONTEXT, turns left after this:", stickyRecallTurnsRemaining);
    } else if (looksLikeStatusQuery) {
      console.log("FETCHING LIVE SYSTEM STATUS");
      const [ollamaHealthy, searxngHealthy, speechHealthy] = await Promise.all([
        isServiceHealthy(OLLAMA_URL.replace(/\/api\/generate$/, "/api/version")),
        isServiceHealthy(`${SEARXNG_URL}/healthz`),
        isServiceHealthy(`${SPEECH_SERVICE_URL}/health`)
      ]);
      const statusServices = [
        { name: "Ollama (language model)", healthy: ollamaHealthy },
        { name: "SearXNG (web search)", healthy: searxngHealthy },
        { name: "Speech service (voice input/output)", healthy: speechHealthy }
      ];
      const healthyCount = statusServices.filter(s => s.healthy).length;
      const coreIntegrityPercent = (healthyCount / statusServices.length) * 100;
      const gpu = await getGpuStats();

      recallContext = `--- LIVE SYSTEM STATUS ---\n` +
        `Core Integrity: ${coreIntegrityPercent.toFixed(2)}% (${healthyCount}/${statusServices.length} services healthy)\n` +
        statusServices.map(s => `- ${s.name}: ${s.healthy ? "UP" : "DOWN"}`).join("\n") +
        (gpu
          ? `\nNeural Load (GPU utilization): ${gpu.utilizationPercent}%\nModel Temp (GPU temperature): ${gpu.temperatureC}°C\nVRAM: ${gpu.vramUsedMB}MB / ${gpu.vramTotalMB}MB`
          : `\nGPU stats unavailable (no NVIDIA GPU detected, or nvidia-smi isn't on PATH).`) +
        `\n--- END LIVE SYSTEM STATUS ---\n` +
        `Answer the user's question using this real, current status data. If any service is DOWN, name it specifically. Do not guess or make up different numbers.\n\n`;

      console.log("LIVE STATUS CONTEXT:");
      console.log(recallContext);
    } else if (looksLikeVisionStatusQuery) {
      console.log("FETCHING LIVE VISION STATUS");
      let visionStatusFact: string;
      try {
        const visionRes = await fetch(`${VISION_SERVICE_URL}/status`, { signal: AbortSignal.timeout(1500) });
        if (!visionRes.ok) throw new Error(`vision service returned ${visionRes.status}`);
        const { identity, camera_ok } = await visionRes.json() as { identity: string | null; camera_ok: boolean };
        visionStatusFact = !camera_ok
          ? "The camera itself can't currently be accessed (it may be in use by another application, like the Windows Camera app, or physically disconnected) — there's no live view to report on."
          : identity === null
            ? "The camera does not currently see anyone in view."
            : identity === "unknown"
              ? "The camera currently sees someone in view, but their face isn't one that's been enrolled/recognized."
              : `The camera currently sees ${identity} in view.`;
      } catch {
        visionStatusFact = "The vision service isn't currently running or reachable, so there's no live camera data available right now.";
      }

      recallContext = `--- LIVE VISION STATUS ---\n${visionStatusFact}\n--- END LIVE VISION STATUS ---\n` +
        `Answer the user's question using this real, current camera data, and nothing else — do not blend it with guesses or unrelated conversation history. These are three distinct, mutually exclusive situations; say specifically which one applies, in your own words: (1) the camera itself is inaccessible right now (e.g. blocked by another app) — this is NOT the same as nobody being there, say explicitly that the camera can't be reached; (2) the camera works and currently sees nobody; (3) the camera works and sees someone (named, or unrecognized). Do not invent a name.\n\n`;

      console.log("LIVE VISION STATUS CONTEXT:");
      console.log(recallContext);
    } else if (looksLikeHardwareQuery) {
      console.log("FETCHING LIVE HARDWARE STATS");
      const gpu = await getGpuStats();
      const hardwareFact = gpu
        ? `GPU: NVIDIA card detected. VRAM: ${gpu.vramUsedMB}MB used / ${gpu.vramTotalMB}MB total (${(gpu.vramTotalMB / 1024).toFixed(1)}GB total). Utilization: ${gpu.utilizationPercent}%. Temperature: ${gpu.temperatureC}°C.`
        : "No NVIDIA GPU was detected (or nvidia-smi isn't on PATH) — this only supports NVIDIA cards right now, the same limitation the HUD's own GPU stats have.";

      recallContext = `--- LIVE HARDWARE STATUS ---\n${hardwareFact}\n--- END LIVE HARDWARE STATUS ---\n` +
        `Answer the user's question using this real, current hardware data. Do not guess or make up different numbers — if no GPU was detected, say so plainly rather than inventing specs.\n\n`;

      console.log("LIVE HARDWARE CONTEXT:");
      console.log(recallContext);
    } else if (looksLikeModelRecommendQuery) {
      console.log("FETCHING MODEL RECOMMENDATION DATA");
      const gpu = await getGpuStats();
      const pulled = await listPulledModels();
      const recommendation = buildModelRecommendationData(pulled, gpu);

      // Each pulled model is labeled fits/exceeds directly in the data
      // (by buildModelRecommendationData) instead of leaving that arithmetic
      // to the LLM — confirmed live that leaving it implicit let the model
      // recommend a 23.9GB model as its "top pick" on a 15.9GB card, backed
      // by a fabricated "it's probably quantized or offloaded" excuse with
      // no real data behind it. The measured size already reflects whatever
      // quantization that model was pulled in — there's nothing more to
      // offload it into.
      const pulledSummary = recommendation.pulled.length > 0
        ? recommendation.pulled.map(m => {
            const fitNote = m.fits === null
              ? "VRAM fit unknown, no GPU detected"
              : m.fits
                ? "fits your VRAM"
                : "EXCEEDS your VRAM — do not recommend this as a primary pick, it will run slow or fail to load fully on the GPU";
            return `- ${m.name} (already pulled, ${m.sizeGB.toFixed(1)}GB on disk — this is real, measured — ${fitNote})`;
          }).join("\n")
        : "(no models currently pulled)";

      const suggestionSummary = recommendation.suggestions.length > 0
        ? recommendation.suggestions.map(m => `- ${m.name} (approx. ${m.approxVramGB}GB — NOT pulled, NOT measured, a rough estimate only)`).join("\n")
        : "(no additional suggestions — either no GPU was detected, or nothing in the reference list clearly fits)";

      const hardwareLine = recommendation.totalVramGB !== null
        ? `Total VRAM detected: ${recommendation.totalVramGB.toFixed(1)}GB.`
        : "No NVIDIA GPU was detected — recommend conservative, CPU-friendly models (small parameter counts) rather than reasoning about VRAM fit at all.";

      recallContext = `--- MODEL RECOMMENDATION DATA ---\n${hardwareLine}\n\nAlready pulled locally (real, measured sizes):\n${pulledSummary}\n\nOther models that would likely fit, if you wanted to pull one (APPROXIMATE — not measured, a rough guide only, manually curated and may be out of date for newer model releases):\n${suggestionSummary}\n--- END MODEL RECOMMENDATION DATA ---\n` +
        `Answer the user's question using this real data. Clearly distinguish already-pulled models (real sizes) from suggestions (approximate, explicitly tell the user these are estimates, not guarantees) — do not present a suggestion as if it were measured. Your top pick MUST be one that fits VRAM (marked "fits your VRAM" above) — never recommend a model marked as exceeding VRAM as a primary/top pick, and never speculate that an oversized model "probably still works" via quantization or offloading; the size shown already accounts for that, so say plainly that it exceeds VRAM and would run slow or fail instead.\n\n`;

      console.log("MODEL RECOMMENDATION CONTEXT:");
      console.log(recallContext);
    } else if (looksLikeHeadlinesQuery) {
      console.log("FETCHING TODAY'S HEADLINES");
      const results = await fetchTodaysHeadlines();
      recallContext = results.length > 0
        ? `--- TODAY'S NEWS HEADLINES ---\n` +
          results.map((r, i) => `${i + 1}. ${r.title}\n${r.description}\n${r.url}`).join("\n\n") +
          `\n--- END TODAY'S NEWS HEADLINES ---\n` +
          `Summarize these as today's headlines for the user. ` +
          `Don't list the URLs unless asked — but if the user later asks for the link(s)/source(s), use the exact URLs shown above. Never invent a URL that isn't listed there.\n\n`
        : `--- NOTE: No current headlines could be retrieved (news search may not be configured). Tell the user you couldn't find today's news. ---\n\n`;

      // Keep these results (with real URLs) available for a follow-up like
      // "give me the link to the sites you used".
      stickySearchContext = recallContext;
      stickySearchTurnsRemaining = STICKY_RECALL_FOLLOWUP_TURNS;
      stickySearchTopic = `The user asked for today's news headlines (${JSON.stringify(message)}).`;
    } else if (looksLikeWeatherQuery) {
      const place = placeFromMessage(message) ?? weatherHomeLocation();
      const report = place ? await getWeatherReport(place) : null;
      console.log(`[weather] ${place ? `forecast for "${place}": ${report ? report.place : "not found / unavailable"}` : "no place named and no home location known"}`);
      if (report) {
        recallContext = `--- WEATHER FORECAST FOR ${report.place.toUpperCase()} (live from Open-Meteo) ---\n${report.text}\n--- END WEATHER FORECAST ---\n` +
          `This is real, current forecast data — answer from it, don't say you can't check the weather or send the user to a website. ` +
          `For the day or time asked about, give the high and low, the chance of rain, and anything notable (heavy rain, strong wind or gusts, frost). ` +
          `Keep it short and natural to say out loud, e.g. "Tomorrow in Belfast it'll be overcast, with a high of 8 and a low of 5, and only a 2% chance of rain." ` +
          `Give more detail (hourly, other days) only if asked.\n\n`;
        stickySearchContext = recallContext;
        stickySearchTurnsRemaining = STICKY_RECALL_FOLLOWUP_TURNS;
        stickySearchTopic = `The user asked about the weather (${JSON.stringify(message)}); a forecast for ${report.place} was fetched.`;
      } else if (!place) {
        recallContext = `--- NOTE: The user asked about the weather but didn't say where, and you don't know where they live. Ask which town or city they mean. ---\n\n`;
      } else {
        recallContext = `--- NOTE: The weather forecast for "${place}" couldn't be fetched (place not found, or the forecast service is unreachable). Say so briefly; if they named a place, ask them to check the spelling. ---\n\n`;
      }
    } else if (looksLikeSearchQuery) {
      // Searching with the raw message tanks result quality — conversational
      // filler ("Hey Noah, I should have granted you...") dilutes relevance
      // ranking and returns homepages instead of actual content. Have the
      // model distill a real search query first.
      const queryExtractionPrompt = searchQueryPrompt(message);
      // CHAT_MODEL rather than this turn's model: noah:4b is trained for this.
      const rawQuery = await callOllama(queryExtractionPrompt, 30, false, undefined, CHAT_MODEL);
      const searchQuery = rawQuery.replace(/["'\n]+/g, " ").trim() || message;

      console.log("PROACTIVE WEB SEARCH TRIGGERED — extracted query:", searchQuery);
      const results = await webSearch(searchQuery);
      recallContext = results.length > 0
        ? `--- WEB SEARCH RESULTS FOR "${searchQuery}" ---\n` +
          results.map((r, i) => `${i + 1}. ${r.title}\n${r.description}\n${r.url}`).join("\n\n") +
          `\n--- END WEB SEARCH RESULTS ---\n` +
          `Answer the user's question using these results. If they don't actually answer it, say so honestly instead of guessing. ` +
          `Don't list the URLs unless asked — but if the user later asks for the link(s)/source(s), use the exact URLs shown above. Never invent a URL that isn't listed there.\n\n`
        : `--- NOTE: The web search for "${searchQuery}" returned no results (or web search isn't configured). Tell the user you couldn't find current information on this. ---\n\n`;

      // Keep these results (with real URLs) available for a follow-up like
      // "give me the link to the sites you used".
      stickySearchContext = recallContext;
      stickySearchTurnsRemaining = STICKY_RECALL_FOLLOWUP_TURNS;
      stickySearchTopic = `The user asked ${JSON.stringify(message)}; the web search was for "${searchQuery}".`;
    } else if (isStickySearchFollowup) {
      recallContext = stickySearchContext.replace(
        "Don't list the URLs unless asked — but if the user later asks for the link(s)/source(s), use the exact URLs shown above. Never invent a URL that isn't listed there.",
        "The user is now asking about this follow-up — use the exact URLs shown above if they're asking for links or sources. Never invent a URL that isn't listed there."
      );
      stickySearchTurnsRemaining--;

      console.log("USING STICKY SEARCH CONTEXT, turns left after this:", stickySearchTurnsRemaining);
    } else if (looksLikeDocumentQuestion) {
      const activeDocument = documentStore.get(currentDocumentId!)!;
      const relevantChunks = await retrieveRelevantChunks(currentDocumentId!, message, 5);

      console.log("RETRIEVING FROM DOCUMENT:", activeDocument.fileName, "| chunks found:", relevantChunks.length);

      recallContext = relevantChunks.length > 0
        ? `--- RELEVANT EXCERPTS FROM "${activeDocument.fileName}" ---\n` +
          relevantChunks.map((c, i) => `[Excerpt ${i + 1}]\n${c}`).join("\n\n") +
          `\n--- END EXCERPTS ---\n` +
          // Explicit and blunt on purpose, same reasoning as the vision
          // prompt above: this model has a trained habit of reflexively
          // denying capabilities it actually has in this exact turn.
          `Answer the user's question using these excerpts from the attached document — you have direct access to them, this is not secondhand information. Never claim you can't read documents or don't have access to it; that would be false here. If the excerpts don't actually answer the question, say so honestly instead of guessing.\n\n`
        : `--- NOTE: No relevant excerpts were found in "${activeDocument.fileName}" for this question. ---\n\n`;
    }

    // A "live status" answer is defined entirely by current state, not by
    // consistency with what was said before — but recentHistory gets baked
    // into every other prompt unconditionally, and confirmed directly: after
    // several turns of the camera genuinely being blocked, the model kept
    // repeating "camera inaccessible" even once given a fresh fact saying it
    // now works, anchoring on its own prior answers over the live data. For
    // these two intents specifically, omit history so the fresh fact is the
    // only thing in the room.
    const isFreshLiveStatusQuery = looksLikeStatusQuery || looksLikeVisionStatusQuery || looksLikeHardwareQuery || looksLikeModelRecommendQuery;
    // After the question, where a small model heeds it: the permanent facts sit
    // higher up and would otherwise answer "what did I tell you about my job?"
    // without a word about the conversation that was found.
    const recallReminder = recallContext.startsWith("--- ARCHIVED MENTIONS")
      ? `\n\n(Old conversations were found above: say what was said in them, not only what you already know.)`
      : "";
    const fullPrompt = wantsModification
      ? `System Instruction:\n${metaSystemInstruction}\n\n` + `User Request:\n${message}`
      : isFreshLiveStatusQuery
        ? `System Instruction:\n${metaSystemInstruction}\n\n` + recallContext + `User Request:\n${message}`
        : `System Instruction:\n${metaSystemInstruction}\n\n` + recallContext + `Conversation History:\n${recentHistory}\n\n` + `User Request:\n${message}` + recallReminder;
    
    console.log("WANTS MODIFICATION:", wantsModification);
    console.log("PROMPT SENT TO MODEL:");
    console.log(fullPrompt);

    console.log(`[MODEL] ${selectedModel} | complex=${isComplex}`);

   
    let aiResponse = await callOllamaStreamed(fullPrompt, isComplex ? 3000 : 300, wantsDeeperThinking);
    const firstReply = aiResponse;

    console.log("RAW AI RESPONSE:");
    console.log(aiResponse);


    const UNCERTAINTY_PATTERN = /\b(i don'?t know|i do not know|i'?m not (sure|aware|certain)|i am not (sure|aware|certain)|i (can'?t|cannot) (verify|confirm|access)|as of my (last|knowledge)|i (don'?t|do not) have (\w+\s+){0,3}(access|information|real-time|up-to-date|current|internet|any (record|knowledge)|the (latest|current))|beyond my (knowledge|training)|no (real-time|live) (access|data)|i'?m unable to (access|verify|confirm)|i am unable to (access|verify|confirm))\b/i;

    // Checked before the search tag — a turn only takes one action, and an
    // MCP tool call is a more deliberate, specific signal than the
    // uncertainty fallback below. If no MCP tag is present this is a no-op
    // (mcpToolMatch stays null, everything below behaves exactly as before).
    const mcpToolMatch = aiResponse.match(MCP_TOOL_TAG_PATTERN);

    if (mcpToolMatch) {
      const qualifiedName = mcpToolMatch[1].trim();
      console.log("MCP TOOL CALL REQUESTED:", qualifiedName);

      // Greedy first-{-to-last-} match, same technique already used for the
      // self-modification JSON block and the system panel's pros/cons JSON
      // — reliable here specifically because the model is instructed to
      // respond with nothing but the tag and the JSON, so there's only one
      // JSON object in the whole response to find.
      const jsonMatch = aiResponse.match(/\{[\s\S]*\}/);
      let toolArgs: Record<string, unknown> = {};
      if (jsonMatch) {
        try {
          toolArgs = JSON.parse(jsonMatch[0]);
        } catch {
          console.warn("MCP TOOL CALL: couldn't parse arguments JSON, calling with no arguments:", jsonMatch[0]);
        }
      }

      let mcpContext: string;
      try {
        const toolResult = await callMcpTool(qualifiedName, toolArgs);
        // Confirmed live: without the blunt "the call already happened,
        // you already have the answer" framing, the model would parrot
        // "I don't have access to that file" out of habit from its own
        // earlier system instructions, in the same breath as correctly
        // quoting the real tool result that contradicts it.
        mcpContext = `--- TOOL RESULT FROM "${qualifiedName}" ---\n${toolResult}\n--- END TOOL RESULT ---\n` +
          `The tool call above has ALREADY happened and succeeded — this is real, current data, not a hypothetical. Answer the user's original question directly using it. Do not say you don't have access, do not ask for a file path or for permission, and do not invent details beyond what's shown above — you already have everything you need.\n\n`;
      } catch (err: any) {
        console.warn("MCP TOOL CALL FAILED:", err.message);
        mcpContext = `--- NOTE: The tool "${qualifiedName}" failed: ${err.message}. Tell the user honestly that the tool call failed rather than guessing an answer. ---\n\n`;
      }

      const followUpPrompt = `System Instruction:\n${metaSystemInstruction}\n\n` + mcpContext + `Conversation History:\n${recentHistory}\n\n` + `User Request:\n${message}`;
      if (canStream) streamWrite({ type: "reset", status: "Checking your files..." });
      aiResponse = await callOllamaStreamed(followUpPrompt, isComplex ? 3000 : 400, wantsDeeperThinking);

      console.log("FINAL AI RESPONSE AFTER MCP TOOL CALL:");
      console.log(aiResponse);
    }

    // Does the reply say Noah is doing, or has done, something? The sentences that might are picked
    // out by pattern; the 4B says what kind of thing they claim. What really ran is known here, so
    // a claim nothing backs can be put right (a search is run; anything else is replaced).
    const claimMemo = new Map<string, ClaimKind>();
    const judgeClaim = async (reply: string): Promise<ClaimKind> => {
      const sentences = claimSentences(reply);
      if (!sentences.length) return "NONE";
      const key = sentences.join("\n");
      const known = claimMemo.get(key);
      if (known) return known;
      let kind: ClaimKind = "NONE";
      try {
        kind = parseClaim(await callOllamaModel(claimPrompt({ message, sentences }), 5, CHAT_MODEL, 20000, 0)) ?? "NONE";
      } catch (err: any) {
        console.log(`[claim] check failed (${err.message}) — leaving the reply as it is`);
      }
      claimMemo.set(key, kind);
      if (kind !== "NONE") console.log(`[claim] The reply says it is doing or has done something (${kind}): ${sentences.join(" / ").slice(0, 200)}`);
      return kind;
    };
    let searchedThisTurn = recallContext.includes("--- WEB SEARCH RESULTS FOR");
    const searchMatch = !mcpToolMatch ? aiResponse.match(SEARCH_TAG_PATTERN) : null;
    const soundsUncertain = !mcpToolMatch && isPlainChatTurn && !searchMatch && UNCERTAINTY_PATTERN.test(aiResponse);
    // "Let me search for that data now." / "I'm checking the Met Office
    // source..." / "Would you like me to try searching...?" with no tag —
    // seen live several turns running, with the search never happening. The
    // prompt now says to use the tag instead; if the model still announces
    // or offers a search, do it rather than leave the promise hanging.
    const PROMISED_SEARCH_PATTERN = /\b(?:let me|i'?ll|i will|i'?m going to|i'?m|i am|would you like me to|do you want me to|want me to|shall i|should i)\s+(?:quickly\s+|now\s+|go and\s+|try\s+(?:and\s+)?)?(?:search(?:ing)?|look(?:ing)?\s+(?:it\s+|that\s+|this\s+)?up|look(?:ing)?\s+(?:online|into (?:it|that|this))|check(?:ing)?\s+(?:online|the\s+(?:web|internet|met office|bbc|forecast|latest|sources?|websites?|sites?|links?))|do(?:ing)?\s+a\s+(?:web\s+|quick\s+)?search|run(?:ning)?\s+a\s+(?:web\s+|quick\s+)?search)\b/i;
    // The search for this message already ran (its results are in the prompt) but the reply is still
    // "Searching... now": seen live, twice. Ask again, with the results, instead of searching a second time.
    const searchAlreadyRan = recallContext.includes("--- WEB SEARCH RESULTS FOR");
    if (searchAlreadyRan && !mcpToolMatch && !searchMatch && (isSearchPromise(aiResponse) || PROMISED_SEARCH_PATTERN.test(aiResponse))) {
      console.log("[search] The reply promised a search that had already run — asking again with the results.");
      if (canStream) streamWrite({ type: "reset", status: "One moment..." });
      let again = "";
      try {
        again = (await callOllamaModel(fullPrompt + ALREADY_SEARCHED_NOTE, isComplex ? 3000 : 400, selectedModel, 90000, 0.3)).trim();
      } catch (err: any) {
        console.warn("[search] The retry failed:", err.message);
      }
      aiResponse = again && !isSearchPromise(again) && !PROMISED_SEARCH_PATTERN.test(again) && !/\[(SEARCH|MCP_TOOL):/.test(again)
        ? again
        : searchFallbackReply(searchQueryUsed(recallContext), searchResultsIn(recallContext));
    }
    const promisedByPattern = PROMISED_SEARCH_PATTERN.test(aiResponse) || isSearchPromise(aiResponse);
    // Wordings the patterns don't know: the 4B says whether the reply claims a search.
    const promisedByJudge = !promisedByPattern && !mcpToolMatch && !searchMatch && !soundsUncertain && searchAllowed && !searchAlreadyRan && !searchedThisTurn
      && (await judgeClaim(aiResponse)) === "SEARCH";
    const promisedSearch = !mcpToolMatch && !searchMatch && !soundsUncertain && searchAllowed && !searchAlreadyRan && (promisedByPattern || promisedByJudge);

    if (searchMatch || soundsUncertain || promisedSearch) {
      // Whatever was streamed (nothing for a tag; the unsure answer for
      // soundsUncertain; "let me search" for promisedSearch) is replaced by
      // the answer from the search results.
      if (canStream) streamWrite({ type: "reset", status: "Searching the web..." });
      searchedThisTurn = true;
      let searchQuery: string;
      if (searchMatch) {
        searchQuery = searchMatch[1].trim();
        console.log("WEB SEARCH REQUESTED (via tag):", searchQuery);
      } else {
        console.log(promisedSearch
          ? "MODEL PROMISED A SEARCH WITHOUT DOING IT — searching now. Raw response was:"
          : "MODEL SOUNDED UNCERTAIN — retrying with search. Raw response was:", aiResponse);
        // The message alone can be "yes please" or "check the Met Office";
        // the reply says what was going to be searched for.
        const queryExtractionPrompt = searchQueryPrompt(promisedSearch ? `${message} (context — the assistant had just said: ${aiResponse.slice(0, 300)})` : message);
        const rawQuery = await callOllama(queryExtractionPrompt, 30, false, undefined, CHAT_MODEL);
        searchQuery = rawQuery.replace(/["'\n]+/g, " ").trim() || message;
        console.log("EXTRACTED QUERY:", searchQuery);
      }

      const results = await webSearch(searchQuery);
      const searchContext = results.length > 0
        ? `--- WEB SEARCH RESULTS FOR "${searchQuery}" ---\n` +
          results.map((r, i) => `${i + 1}. ${r.title}\n${r.description}\n${r.url}`).join("\n\n") +
          `\n--- END WEB SEARCH RESULTS ---\n` +
          `Answer the user's original question using these results. If they don't actually answer it, say so honestly instead of guessing. ` +
          `Don't list the URLs unless asked — but if the user later asks for the link(s)/source(s), use the exact URLs shown above. Never invent a URL that isn't listed there.\n\n`
        : `--- NOTE: The web search for "${searchQuery}" returned no results (or web search isn't configured). Tell the user you couldn't find current information on this. ---\n\n`;

      // Keep these results (with real URLs) available for a follow-up like "give me the link to the sites you used".
      stickySearchContext = searchContext;
      stickySearchTurnsRemaining = STICKY_RECALL_FOLLOWUP_TURNS;
      stickySearchTopic = `The user asked ${JSON.stringify(message)}; the web search was for "${searchQuery}".`;

      // The search has already happened, so the "reply with [SEARCH: ...]"
      // instruction is taken out of this second prompt. Left in, the model
      // sometimes asked to search again when the results were thin (seen
      // live with a weather question), and that raw tag was shown as
      // Noah's reply.
      const followUpSystemInstruction = searchInstructions
        ? metaSystemInstruction.replace(searchInstructions, "")
        : metaSystemInstruction;
      const followUpPrompt = `System Instruction:\n${followUpSystemInstruction}\n\n` + searchContext +
        `You have already searched the web for this — do not output a [SEARCH: ...] tag. Answer from the results above, or say honestly that they didn't answer it.\n\n` +
        `Conversation History:\n${recentHistory}\n\n` + `User Request:\n${message}`;

      aiResponse = await callOllamaStreamed(followUpPrompt, isComplex ? 3000 : 400, wantsDeeperThinking);

      console.log("FINAL AI RESPONSE AFTER SEARCH:");
      console.log(aiResponse);

      // Told to answer from the results, it can still say "Searching... now": say what was found instead.
      if (isSearchPromise(aiResponse)) {
        console.warn("[search] The answer after the search was another promise to search — summarising the results instead.");
        aiResponse = searchFallbackReply(searchQuery, results);
      }
      // Safety net: never show a raw search tag. Strip it, and if nothing's
      // left, say what happened instead.
      if (SEARCH_TAG_PATTERN.test(aiResponse)) {
        console.warn("[search] Model asked to search again after getting results — not showing the tag.");
        const withoutTag = aiResponse.replace(new RegExp(SEARCH_TAG_PATTERN.source, "gi"), "").trim();
        if (withoutTag) {
          aiResponse = withoutTag;
        } else if (results.length > 0) {
          aiResponse = `I searched for "${searchQuery}" but the results didn't clearly answer it. The closest match was "${results[0].title}" (${results[0].url}).`;
        } else {
          aiResponse = `I searched for "${searchQuery}" but couldn't find anything — the search came back empty.`;
        }
      }
    }

    clearTimeout(timeout);

    console.log("RESPONSE LENGTH:", aiResponse?.length ?? 0);

    let jsonModifications: Modification[] = [];
    let isPureJsonResponse = false;
    let matchedJsonBlock = "";

    try {
      const jsonMatch = aiResponse.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        const parsed = JSON.parse(jsonMatch[0]);
        isPureJsonResponse = true;
        matchedJsonBlock = jsonMatch[0];

        pendingCommit = parsed.commit ?? null;

        if (Array.isArray(parsed.modifications)) {
            jsonModifications =
                parsed.modifications as Modification[];

            console.log(
                "JSON MODIFICATIONS FOUND:",
                jsonModifications.length
            );
        }
      }
    } catch {
      // Not JSON, continue normally
    }
    
    // Parse out potential updates
    const pattern =  /\[UPDATE:\s*([^\]]+)\]\s*\n*\s*```[\w]*\n([\s\S]*?)```/g;
    const updates: { filepath: string; content: string }[] = [];
    let match;

    while ((match = pattern.exec(aiResponse)) !== null) {
      updates.push({
        filepath: match[1].trim(),
        content: match[2].trim()
      });
    }

    const hasAnyProposal = updates.length > 0 || jsonModifications.length > 0;

    // Noah is sometimes asked to modify memory/personality but just chats back without actually proposing any changes
    // Catches that here instead of forwarding the false confirmation.
    const silentModificationFailure = wantsModification && !hasAnyProposal;

    if (silentModificationFailure) {
      console.warn("MODIFICATION REQUEST PRODUCED NO PROPOSAL — model replied without drafting a change:", aiResponse);
    }

    // The 4B, told it was repeating itself, gave the same reply again (seen live, three times in a
    // row). One retry that shows it what it said and asks for something different; if it still
    // repeats, say so plainly instead of saying it a fourth time.
    // Only a reply written fresh for this message: a search or status answer can repeat legitimately.
    if (aiResponse === firstReply && !isFreshLiveStatusQuery && !wantsModification && !hasAnyProposal && !isPureJsonResponse && !/\[(SEARCH|MCP_TOOL):/.test(aiResponse)) {
      const previousReply = lastAssistantLine(conversationHistory);
      if (repeatsPrevious(aiResponse, previousReply)) {
        console.log("[repeat] The reply is the previous one again — asking once for a different one.");
        if (canStream) streamWrite({ type: "reset", status: "One moment..." });
        let again = "";
        try {
          again = (await callOllamaModel(fullPrompt + notAgainNote(previousReply!), isComplex ? 3000 : 300, selectedModel, 90000, 0.9)).trim();
        } catch (err: any) {
          console.warn("[repeat] The retry failed:", err.message);
        }
        aiResponse = again && !/\[(SEARCH|MCP_TOOL):/.test(again) && !repeatsPrevious(again, previousReply) ? again : NOTHING_NEW_REPLY;
      }
    }

    // With a model of their own open, the reply can end in an offer from earlier in the chat ("Want
    // me to make a 3D model of that new GPU setup?") that nobody asked for. Dropped before offers
    // are remembered, so a "yes" can't start something unwanted.
    if (!wantsModification && !hasAnyProposal && !isPureJsonResponse && openEditableModel(openModelId)) {
      const withoutOffer = dropStrayGenerationOffer(aiResponse, message);
      if (withoutOffer) {
        console.log("[model] The reply ended with an offer to make something nobody asked for — dropped.");
        if (canStream) streamWrite({ type: "reset", status: "One moment..." });
        aiResponse = withoutOffer;
      }
    }

    // A picture or 3D model can't have been made on this turn (those
    // pipelines return earlier). A reply that says one is being made becomes
    // an honest offer; an offer is remembered so "yes" really makes it.
    const madeInReply = !wantsModification && !hasAnyProposal && !isPureJsonResponse ? generationInReply(aiResponse) : null;
    if (madeInReply?.kind === "3D" && !has3DModel()) {
      if (canStream) streamWrite({ type: "reset", status: "One moment..." });
      // A claim is wrong from start to finish. An offer is usually one sentence
      // on the end of a real answer, so only that goes.
      aiResponse = madeInReply.claim
        ? NO_3D_REPLY
        : aiResponse.split(/(?<=[.!?])\s+/).filter(line => !GENERATION_OFFER["3D"].test(line)).join(" ") || NO_3D_REPLY;
    } else if (madeInReply) {
      const request = await generationRequestFor(madeInReply.kind, aiResponse);
      if (request) {
        pendingGenerationOffer = { request, createdAt: Date.now() };
        console.log(`[offer] Noah ${madeInReply.claim ? "claimed" : "offered"} to make something — a yes will run: ${request}`);
      }
      if (madeInReply.claim) {
        console.log("MODEL CLAIMED A PICTURE/3D MODEL WAS BEING MADE — nothing was. Raw response was:", aiResponse);
        if (canStream) streamWrite({ type: "reset", status: "One moment..." });
        const what = request ? request.replace(/^(make|generate) /, "") : null;
        aiResponse = what
          ? `I haven't started that yet. Want me to ${madeInReply.kind === "3D" ? "make" : "generate"} ${what}?`
          : `I haven't actually started anything. Tell me what you'd like — for example "make a 3D model of a fox" or "generate a picture of a fox" — and I'll make it.`;
      }
    }

    // The catch-all: a reply that still says Noah is doing or has done something nothing did. The
    // nets above handle the claims we knew the wording of; this asks the 4B about the rest. What
    // is left is the plain truth, and that is what goes into the chat history too, so it can't be
    // copied next turn.
    if (!madeInReply && !wantsModification && !hasAnyProposal && !isPureJsonResponse && !/\[(SEARCH|MCP_TOOL):/.test(aiResponse)) {
      const claim = await judgeClaim(aiResponse);
      const ran: Ran = { search: searchedThisTurn, tool: !!mcpToolMatch, data: /^--- (?!NOTE)[A-Z]/m.test(recallContext) };
      if (!claimBacked(claim, ran)) {
        const honest = withoutFalseClaim(aiResponse, claim);
        console.log(`[claim] Nothing ran for that (${claim}) — the reply is changed to say so.`);
        recordClaim(claim, aiResponse, honest);
        if (canStream) streamWrite({ type: "reset", status: "One moment..." });
        aiResponse = honest;
      }
    }

    // With a model of the user's own open, the chat model can't edit it: an offer to ("Want me to do
    // that now?") would be answered by a yes that does nothing, so the offer becomes how to ask.
    if (!wantsModification && !hasAnyProposal && !isPureJsonResponse && openEditableModel(openModelId)) {
      const fixed = replaceEditOffer(aiResponse);
      if (fixed) {
        console.log("[model] The reply offered an edit the edit tool can't act on a yes to — replaced with how to ask.");
        if (canStream) streamWrite({ type: "reset", status: "One moment..." });
        aiResponse = fixed;
      }
    }

    // Noticed a lasting personal detail in a normal chat message? Ask before
    // remembering it (answered by the MEMORY_YES/NO check at the top of
    // this handler). Skipped for explicit "remember ..." requests (those go
    // through wantsModification) and while a print confirmation is pending,
    // since both would be answered with a bare "yes". Runs on any turn that
    // reaches here (plain chat, search/recall follow-ups, document
    // questions) — action requests like Fusion/image generation return
    // earlier and never get this far.
    if (!wantsModification && !hasAnyProposal && !isPureJsonResponse && !pendingPrintJob && !pendingGenerationOffer && aiResponse.trim() && !/\[(SEARCH|MCP_TOOL):/.test(aiResponse)) {
      const suggestion = await suggestMemoryFact(message);
      if (suggestion) {
        pendingMemorySuggestion = suggestion;
        pendingBenchmarkOffer = null;
        aiResponse = `${aiResponse.trim()}\n\nBy the way — want me to remember that ${suggestion.phrase}?`;
        console.log(`[memory] Offering to remember ${suggestion.key} = ${JSON.stringify(suggestion.value)}`);
      } else if (BENCHMARK_OFFER_PATTERN.test(aiResponse) && !/\b(reasoning|quality|accura|logic|math|knowledge|coding)\w*/i.test(aiResponse.match(BENCHMARK_OFFER_PATTERN)![0])) {
        // Noah offered to test model speed — remember which models, so a
        // "yes" runs it for real instead of him backing out.
        const models = resolveModelMentions(`${message}\n${aiResponse}`, await listPulledModels());
        if (models.length > 0) {
          pendingBenchmarkOffer = { models, createdAt: Date.now() };
          console.log("[benchmark] Noah offered a benchmark of:", models.join(", "));
        }
      }
    }

    if (!aiResponse.includes("I cannot execute") && !aiResponse.includes("I am an AI model")) {

      const isRefusal = aiResponse.includes("cannot execute") || aiResponse.includes("cannot modify") || aiResponse.includes("I am an AI model");

      if (!isRefusal) {
        const historySafeResponse = silentModificationFailure
          ? "[Modification request failed: no change was drafted]"
          : isPureJsonResponse
          ? `[Proposed modification: ${pendingCommit?.title ?? "changes drafted"}]`
          : aiResponse.replace(
              /\[UPDATE:.*?\]\s*```[\s\S]*?```/g,
              "[UPDATE GENERATED]"
            );

        conversationHistory.push(`Assistant${channelTag}: ${historySafeResponse}`);
        saveHistory();
      }
    }

    if (silentModificationFailure) {
      return res.json({
        response: "That didn't actually save — I wasn't able to draft the change, so nothing was updated. Try again, or rephrase it (e.g. \"remember that ...\").",
        hasProposedChanges: false
      });
    }

    let hasProposedChanges = false;
    let gitDiff = "";

    if ( updates.length > 0 || jsonModifications.length > 0 ) {      
      
      // Changing Noah's own personality or files is admin-only. Notes in
      // memory.json are open to anyone (the owner still approves the diff).
      const onlyMemory = jsonModifications.every((m: any) => m.file === MEMORY_FILE) && updates.every((u: any) => u.filepath === MEMORY_FILE);
      if (!onlyMemory && !(await getAdmin()).admin) {
        return res.json({
          response: adminDeniedReply("Changing how I'm built or how I behave") + " Nothing was changed.",
          hasProposedChanges: false
        });
      }

      // 1. Ensure clean workspace status before starting a draft branch
      const status = runGitCommand(["status", "--porcelain"]);

      const meaningfulChanges = status
        .split("\n")
        .filter(line =>
          line.trim() &&
          !line.includes("memories/history/active.json") &&
          !line.includes("memories/memory.json")
        );

      if (meaningfulChanges.length > 0) {
        return res.json({
          response: "I attempted to draft changes, but the local workspace has uncommitted files. Please resolve them first.",
          hasProposedChanges: false
        });
      }

      // 2. Checkout new draft branch
      const branchName = `feature/ai-${Date.now()}`;
      const startingBranch = runGitCommand(["branch", "--show-current"]) || "master";

      runGitCommand([ "checkout", "-b", branchName]);

      activeDraftBranch = branchName;
      pendingFiles = [];
      let skippedEdits = 0;

      // 3. Write drafts to disk
      for (const mod of jsonModifications) {

        if (!ALLOWED_FILES.has(mod.file)) {
          console.warn(
            `Blocked modification attempt: ${mod.file}`
          );
          continue;
        }

        if (mod.action === "replace_text") {

          const currentContent = loadFile(mod.file);

          const updatedContent = replaceExactText(currentContent, mod.match, mod.replace);

          if (updatedContent === null) {
            console.warn(`Edit skipped: the text to replace wasn't found in ${mod.file}`);
            skippedEdits++;
            continue;
          }

          writeFile( mod.file, updatedContent );

          pendingFiles.push(mod.file);
        }

        if (mod.action === "append_file") {

          const currentContent = loadFile(mod.file);

          console.log("BEFORE:");
          console.log(currentContent);

          const updatedContent = currentContent + "\n" + mod.content;

          console.log("AFTER:");
          console.log(updatedContent);

          writeFile(
            mod.file,
            updatedContent
          );

          pendingFiles.push(mod.file);
        }
      
        if (mod.action === "set_json_value") {

          const json = JSON.parse( loadFile(mod.file) );

          const keys = mod.path.split(".");

          let current = json;

          for (let i = 0; i < keys.length - 1; i++) {

            if (!current[keys[i]]) {
              current[keys[i]] = {};
            }

            current = current[keys[i]];
          }

          current[keys[keys.length - 1]] =  mod.value;

          writeFile(  mod.file, JSON.stringify(json, null, 2));

          pendingFiles.push(mod.file);
        }
      }

      

      for (const update of updates) {

        if (!ALLOWED_FILES.has(update.filepath)) {
          console.warn(
            `Blocked modification attempt: ${update.filepath}`
          );
          continue;
        }

        writeFile(update.filepath, update.content);
        pendingFiles.push(update.filepath);
      }

      gitDiff = pendingFiles.length > 0 ? runGitCommand(["diff", "--", ...pendingFiles]) : "";

      // Nothing actually changed (the text to replace wasn't in the file, or
      // the new text was identical): don't leave an empty draft branch for the
      // user to approve — go back and say so.
      if (!gitDiff.trim()) {
        runGitCommand(["checkout", startingBranch]);
        runGitCommand(["branch", "-D", branchName]);
        activeDraftBranch = null;
        pendingFiles = [];
        pendingCommit = null;
        console.warn(`Draft ${branchName} changed nothing — discarded.`);
        return res.json({
          response: "I tried to draft that change, but it didn't alter any file" +
            (skippedEdits > 0 ? " — the text I meant to replace isn't in the file the way I wrote it" : "") +
            ", so there's nothing to review and nothing was updated. Try rephrasing it, or tell me exactly which line to change.",
          hasProposedChanges: false
        });
      }
      hasProposedChanges = true;
      if (skippedEdits > 0) console.warn(`${skippedEdits} edit(s) in this draft were skipped (text not found).`);
    }

    const cleanText = isPureJsonResponse
      ? aiResponse.replace(matchedJsonBlock, "").trim()
      : aiResponse.replace(/\[UPDATE:.*?\]\s*```[\s\S]*?```/g, "").trim();

    res.json({
      response: cleanText || (hasProposedChanges ? "I have drafted the requested changes for your review." : ""),
      commit: pendingCommit,
      hasProposedChanges,
      diff: gitDiff,
      // Lets the frontend clear a stale chip and prompt re-attachment
      // instead of silently resending a dead id forever (e.g. after a
      // server restart, since documentStore is in-memory only).
      ...(currentDocumentId && !hasActiveDocument ? { documentNotFound: true } : {})
    });

  } catch (err: any) {
    res.status(500).json({ error: err.message });
  } finally {
    requestInFlight = false;
  }
});

// API: Approve and Merge
app.post('/api/approve', (req, res) => {
  if (pendingFiles.length === 0) {
    return res.status(400).json({ error: "No pending modifications to approve." });
  }

  // Commit and merge sequence
console.log("ADDING:", pendingFiles);
console.log(runGitCommand(["add", ...pendingFiles]));

console.log("COMMITTING...");

const commitTitle = pendingCommit?.title ?? "chore(ai): self modification";

const commitBody = pendingCommit?.body ?? "No additional description provided.";

console.log(
  runGitCommand([
    "commit",
    "-m",
    commitTitle,
    "-m",
    `${commitBody}\n\nGenerated by N.O.A.H.`
  ])
);

// VS Code's Git extension reads .git/COMMIT_EDITMSG and shows it in the Source Control input box whenever that box is empty. 
// Git already writes this file as part of `git commit -m`, but we write it explicitly here too
try {
  fs.writeFileSync(
    path.join(".git", "COMMIT_EDITMSG"),
    `${commitTitle}\n\n${commitBody}\n\nGenerated by N.O.A.H.\n`
  );
} catch (err) {
  console.warn("Could not write .git/COMMIT_EDITMSG:", err);
}

console.log("CHECKOUT MASTER...");
console.log(
  runGitCommand(["checkout", "master"])
);

console.log("MERGING...");
console.log(
  runGitCommand([
    "merge",
    activeDraftBranch!
  ])
);

  if (activeDraftBranch) {
    runGitCommand([
      "branch",
      "-D",
      activeDraftBranch
    ]);
  }

  activeDraftBranch = null;
  pendingFiles = [];
  pendingCommit = null;
  res.json({ success: true, message: "Changes successfully merged to 'master'!" });
});

// API: Reject and Discard
app.post('/api/reject', (req, res) => {

  if (activeDraftBranch) {

    // Throw away any uncommitted changes
    runGitCommand(["reset", "--hard"]);

    // Go back to master
    runGitCommand(["checkout", "master"]);

    // Delete the draft branch
    runGitCommand([
      "branch",
      "-D",
      activeDraftBranch
    ]);
  }

  activeDraftBranch = null;
  pendingFiles = [];
  pendingCommit = null;

  res.json({
    success: true,
    message: "Changes discarded successfully."
  });
});

// This PC only: Noah has no password, so nothing else on the network may reach
// it. Both loopback addresses, so "localhost" works whichever is tried first.
app.listen(PORT, "127.0.0.1", (error?: Error) => {
  if (error) console.error(`[server] couldn't listen on port ${PORT}: ${error.message}`);
  else console.log(`N.O.A.H. server running at http://localhost:${PORT}`);
});
app.listen(PORT, "::1", (error?: NodeJS.ErrnoException) => {
  // A PC with IPv6 switched off has no ::1, which is fine.
  if (error && error.code !== "EADDRNOTAVAIL") console.warn(`[server] couldn't listen on ::1: ${error.message}`);
});

// Once everything has had time to start (the speech service and the models take a while), check
// it all, log the result, and keep a message for the chat if something is wrong.
if ((process.env.PREFLIGHT_AT_STARTUP ?? "true").toLowerCase() !== "false") {
  setTimeout(() => {
    // If only the speech service is missing it is probably still loading: startupResults checks again a minute later before anything is said.
    startupResults(runAndLogPreflight, ms => new Promise<void>(resolve => setTimeout(resolve, ms)))
      .then(results => {
        const text = startupNotice(results);
        if (text) pendingStartupNotice = { text, at: Date.now() };
      })
      .catch(err => console.warn("[preflight] startup check failed to run:", err.message));
  }, 25_000);
}

// Archive whatever's in the active session before the process actually exits,
// so Ctrl+C behaves the same as typing "end session" instead of leaving
// active.json sitting there until the next startup archives it late.
function shutdown(signal: string) {
  console.log(`\nReceived ${signal}, archiving session before exit...`);
  archiveSession("manual");
  stopSpeechService();
  stopVisionService();
  stopMcpServers();
  globe.stop();
  process.exit(0);
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
// Node documents that Windows delivers SIGHUP when the console window itself
// is closed (as opposed to Ctrl+C, which is SIGINT) — without this, closing
// the terminal window leaves the speech/vision child processes running as
// orphans (camera and mic still active) even though the main server is gone.
process.on("SIGHUP", () => shutdown("SIGHUP"));
// Last-resort backstop for any other exit path (an uncaught exception, or
// something elsewhere calling process.exit() directly without going through
// shutdown() above) — kill() is fire-and-forget, so it's safe to call here
// even though 'exit' handlers can't do async work.
process.on("exit", () => {
  stopSpeechService();
  stopVisionService();
  stopMcpServers();
  globe.stop();
});