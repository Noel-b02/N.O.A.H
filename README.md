# N.O.A.H.

[![Edition](https://img.shields.io/badge/edition-16GB-blue)](https://github.com/Noel-b02/N.O.A.H/releases/tag/noah-16gb-edition)
[![8GB Edition](https://img.shields.io/badge/8GB%20edition-available-lightgrey)](https://github.com/Noel-b02/N.O.A.H/releases/tag/noah-8gb-edition)
[![Releases](https://img.shields.io/badge/releases-view-lightgrey)](https://github.com/Noel-b02/N.O.A.H/releases)

**Your own AI assistant, running entirely on your PC.** Chat with it, talk to it, ask it to search
the web, make pictures, edit and print your 3D models, and drive Fusion 360, with no cloud service
and no account. Nothing is sent to a third-party API by default.

N.O.A.H. (Noel's Operational AI Helper) is a local-first AI agent, not a chatbot wrapped around an
API call. Language models run through [Ollama](https://ollama.com), web search through a local
[SearXNG](https://github.com/searxng/searxng), and speech through Whisper (listening) and Kokoro
(speaking). It remembers past conversations, can use a camera and Telegram if you let it, and can
propose changes to its own source code for you to approve.

## Get started

On Windows, starting from nothing: download `Install-Noah.cmd` and `install-noah.ps1` into one
folder and double-click `Install-Noah.cmd`. It checks what you have, asks before installing anything,
and sets Noah up. The full steps, and the other way in, are under [Setup](#setup).

## Which edition?

| | **16GB edition** | **8GB edition** |
| --- | --- | --- |
| Graphics card | 16GB of VRAM | 8GB of VRAM |
| Where | [`master` branch](https://github.com/Noel-b02/N.O.A.H) and its [release](https://github.com/Noel-b02/N.O.A.H/releases/tag/noah-16gb-edition) | [`8gb-edition` branch](https://github.com/Noel-b02/N.O.A.H/tree/8gb-edition) and its [release](https://github.com/Noel-b02/N.O.A.H/releases/tag/noah-8gb-edition) |
| Chat, voice, search, pictures, 3D-model editing, printing, camera, Telegram | yes | yes |
| Photo-to-3D, once you add it yourself | textured models, multiview, pose-guided | shape only |

Both editions get the same fixes and features, except the generation stages that need the extra
memory. Photo-to-3D itself isn't included in either: it uses Tencent's Hunyuan3D 2.0, whose licence
doesn't apply in the UK, EU or South Korea, so it's optional and you add it yourself (see
`HUNYUAN3D_SETUP.md`).

## What it does

- **Chat**, with a configurable personality (`personality.txt`) and
  persistent conversation memory/recall across sessions. Whole conversations are
  kept (in `memories/`, on your PC), and `memory.json` is copied to
  `memories/backups/` before each change; if it can't be read, the last good
  copy is put back.
  Asking about an old chat searches by meaning as well as by word ("my job"
  finds talk about work), using the local embedding model.
- **Web search**, via a self-hosted SearXNG instance — no external search
  API or key required.
- **Voice**: speech-to-text (Whisper) for input, text-to-speech (Kokoro) for
  spoken replies.
- **Fusion 360 integration**, two ways:
  - *Parametric*: describe simple geometry in words ("a 40mm cube with a
    10mm hole through it") and Noah generates and executes Fusion API code
    directly in your open document.
  - *Image-to-3D* (**optional, not included**: the model's licence doesn't
    apply in the UK, EU or South Korea — see `HUNYUAN3D_SETUP.md`): ask for
    a model of a real subject ("a model of a fox")
    and Noah finds or generates a reference photo, runs it through a local
    image-to-3D model ([Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2)),
    and imports the resulting mesh — including a multiview mode that
    generates consistent side/back views from that one verified photo
    ([Zero123++](https://huggingface.co/sudo-ai/zero123plus-v1.2)) for
    better geometry than a single angle alone. A search-sourced photo caught
    mid-action ("a model of spiderman swinging") gets its pose replaced
    with a cleanly generated neutral-pose image (SDXL + ControlNet-openpose)
    before that step, rather than feeding an unreliable action pose in
    directly. Models are textured/colored by default (Hunyuan3D-2's own
    paint pipeline) — say "shape only" or "no texture" for the older,
    faster bare-geometry path. See `IMAGE_GEN_ROADMAP.md` for the full
    pipeline and what's headed next.
- **Image editing**: attach a photo and ask Noah to restyle it ("make this
  look like a watercolor painting", "make it darker and moodier") via SDXL
  img2img — broad restyling, not pixel-precise edits. See
  `IMAGE_GEN_ROADMAP.md`'s "Image editing / restyling" section for scope
  and known limitations.
- **3D printing**: a generated model can be repaired/validated, sliced with
  Bambu Studio, and sent to a Bambu Lab printer over the local network —
  Noah asks for explicit confirmation before anything actually prints. See
  `PRINTER_SETUP.md`.
- **Editing your own 3D models**: drop an STL, OBJ, GLB or PLY file onto the
  chat (or use the 🧊 button) and tell Noah what to change — "make it 10mm
  taller", "split it in half", "remove the top 5mm", "repair it". Noah works on
  his own copy, so the file you picked is never touched. The first time you
  edit a model he asks whether to edit it directly or keep it and save an
  edited copy, and remembers the answer for that model. "Undo" takes back the
  last direct edit, and the viewer has Download buttons (STL/OBJ/PLY) and
  "send it to Fusion". Say "print it" and Noah checks it fits your printer's
  plate, slices it with Bambu Studio and, when you reply "print", hands it to
  Bambu Connect (see `PRINTER_SETUP.md`). You can call the model by what it is
  ("make the ring fit...", "edit this bracket") as well as "it": Noah matches
  the word against the file name, and if that doesn't say, looks at a picture
  of the model once (the vision model) and remembers what it saw. He can't
  change an opening to suit a finger or a part — only resize the whole model —
  and says so. Files are read as millimetres, and 3MF
  opens too. The mesh work lives in `image23d/model_tool.py`;
  the wording rules in `modelEdit.ts` (checked by `npx tsx scripts/modelcheck.ts`).
  A model made of several separate pieces gets a **Pull apart** button in the viewer:
  an exploded view with each piece moved out from the middle in its own colour (a slider
  sets how far). It is only a picture for looking at; the model isn't changed.
- **Self-modification**: Noah can propose changes to its own source code,
  staged as a draft git branch/commit for you to review and approve or
  discard before anything touches `master`.
- **Vision** (off by default): point a webcam at Noah and he can notice when
  someone familiar — or unfamiliar — shows up, and say something about it.
  Enrollment is chat-driven: attach a photo and say "remember this face as
  X." Ask him to "take a picture" (also from Telegram) or "what am I
  holding?" and he takes one photo, on request only, and shows or answers
  from it. Runs entirely locally and CPU-only. See `VISION_SETUP.md`,
  especially its Privacy section, before enabling.
- **Voice recognition** (optional, 26 MB model): Noah learns who is speaking.
  Say "learn my voice" and talk for about 20 seconds; after that he knows your
  voice, and whenever the camera can see just you while you talk to him he
  learns it a little better by itself. Runs locally on the CPU and keeps only
  numbers, never audio. See `SPEECH_SETUP.md`.
- **Owner-only admin**: only the owner can have Noah name who he has enrolled
  by face or voice, forget or enrol other people, or change his own personality
  and files. The owner is whoever Noah recognises as the owner (their Telegram
  chat, their voice, or the camera seeing them); if he doesn't recognise them,
  typing `unlock` and a PIN opens it for 15 minutes (`set admin pin 1234` to
  set one, `admin lock` to lock it). Everyone else can still chat, add to their
  own face and voice, and have him remember things about themselves (filed under
  their own name). The PIN is typed, never spoken, and never reaches the logs or
  the chat history. Face and voice can be fooled by a photo or a recording, so
  this is a convenience, not a lock on anything dangerous.
- **Learns from corrections**: if Noah reads a message wrong, say so ("that's
  not what I meant", "I wasn't asking you to learn my voice"). He saves what
  the message should have been and uses it on similar ones straight away, with
  no retraining. Only the owner can teach him. Ask "what have you learned from
  my corrections?" to see them, and "forget that lesson" to undo one. It changes
  how he reads a message, never what he's allowed to do. Kept in
  `lessons.json` on your PC.
- **Telegram bot**: text or send voice notes to Noah from anywhere, not just
  the local web UI, and get text + voice-note replies back — the bridge
  reuses Noah's real chat handler, so it can do everything the web UI can.
  Uses long-polling, so no public internet exposure is needed. See
  `TELEGRAM_SETUP.md`.
- **MCP tool support** (optional): connect Noah to MCP (Model Context
  Protocol) servers — spawned as local child processes, no accounts or public
  exposure — and it can call their tools mid-conversation (e.g. reading local
  files). Nothing's configured by default; this is the on-ramp for
  eventually connecting a smart-home MCP server. See `MCP_SETUP.md`.
- **Agent mode**: give Noah a goal via the header's "AGENT" button and it
  plans a rough approach, then — once you run it — works through multiple
  steps on its own (web search, any connected MCP tools), adapting based on
  what it actually finds, until it has an answer or hits its step limit.
  Runs to completion unsupervised once started (this app has no way to
  interrupt a request mid-flight), so review the preview first.
- **Deep research reports**: say "do a deep research report on heat pumps"
  (in chat, by voice or on Telegram) and Noah spends about ten minutes on it:
  he plans a handful of sub-questions, searches for each, opens the pages that
  turn up, takes notes on every one, and writes a report that cites them. The
  report is saved in `reports/` (kept off GitHub) and opens from a button under
  his reply. It says plainly when a page couldn't be read or the sources
  disagree, and the numbered source list is added by code, so a source can't be
  made up. Pages are fetched by Noah's own server, public websites only: the
  address is checked against private ranges (so a site can't point at this PC or
  your home network), redirects are re-checked, and size and time are limited.
  Like a 3D model, it holds the chat while it works.
- **"What song is this?"**: ask by typing, voice or Telegram. On the web page
  Noah listens through the microphone for about twelve seconds (with the
  microphone's noise filters off, since they would remove the music) and names
  the song; on Telegram he asks for a voice note of the music, or you can send a
  music clip as a file. This is the one feature that sends audio off your PC:
  only after you ask, only the short clip, nothing stored. It tries two
  services in order. First [ShazamIO](https://github.com/shazamio/ShazamIO), free
  with no account, but it talks to Shazam's app endpoint without permission, so
  it can stop working whenever Shazam changes something. Second
  [AudD](https://audd.io), the official way, if you add a key to `.env` as
  `AUDD_API_TOKEN` (AudD asks for an account with a trial or subscription); it
  is used when the Shazam helper isn't installed or breaks. To install the Shazam
  helper (needs Python 3.12; this makes its own small environment in
  `song/venv`):
  `python -m venv song\venv` then
  `song\venv\Scripts\python.exe -m pip install shazamio`.
  With neither set up he tells you how.
- **Preflight check**: `npm run preflight` prints a checklist for the Noah that is
  running now: server, chat page, private files, Ollama and its models, web
  search, speech, camera, and whether he can save data. It only looks (it never
  sends a chat message), so it is safe to run while you're using him. A few
  seconds after he starts he runs it himself, adds the result to
  `logs/preflight.log`, and says so once in the chat if something is wrong.
  Things you've switched off on purpose (speech, camera) aren't counted as
  problems. `npm run check` is the separate offline test of the code.
- **Background orb**: a glowing wireframe orb fills the middle of the page, with the
  system readouts and a "run check" button in a panel on its left and the chat in a
  panel on its right. The orb and the panels' borders and labels change colour with
  what Noah is doing: blue when idle, green while he listens, amber while he thinks,
  light blue while he speaks, gold while a tool or service runs (web search, a tool
  call, agent mode, picture or 3D generation) and red on an alert. When a side panel
  is open the layout shrinks to fit (the left panel goes first). Settings has On, Dim
  and Off; Off brings back the plain page and stops drawing, which frees the graphics
  card. It uses a local copy of three.js (in `public/vendor/three`), so it works
  offline.
- **"What I did" card**: under each answer a small closed "what I did · 1.7 s" line opens
  to show how Noah got there: how he took your message, which models he called (and how
  long each took), which local services and outside sites he used, and which tools. It
  records host names and timings only, never the content (`trace.ts`, checked by
  `npx tsx scripts/tracecheck.ts`).
- **PC controls**: "set the volume to 40", "turn it down a bit", "mute", "brightness to
  60%" are done straight away. "Lock my PC" and "put the PC to sleep" ask "say yes to
  confirm" first. There is deliberately no shutdown or restart. A strict wording reader
  decides (it ignores questions, code and talk about other things); the Windows work is
  in `system/sysctl.ps1` (`systemControls.ts`, checked by `npx tsx scripts/systemcheck.ts`).
- **Private-mode audit and offline page**: Settings > Privacy audit lists the outside
  sites Noah has contacted since he started (names and counts only), the addresses the
  page loads from, and any open connection from Noah's processes or Ollama to the
  outside right now, plus which features use the internet (`netAudit.ts`, checked by
  `npx tsx scripts/netauditcheck.ts`). The page itself loads nothing from outside: Tailwind,
  the 3D viewer and the fonts are saved in `public/vendor` with their licences.
- **Wake word "Noah"** (off by default; Settings > Wake word): say "Noah, what's the weather?"
  with no button. Said alone, "Noah" gets a beep and a few seconds to ask. While it is on the
  microphone stays open and a line above the chat box says "Listening for Noah". A cheap
  loudness gate (`public/wakeword.js`) waits for a short burst of speech, and only that burst
  goes to the speech service on this PC (`/api/wake`, one quick Whisper pass) to look for the name;
  nothing is saved and no voice is learned from it. A burst with the name then goes through the
  normal mic path, so replies, voice recognition and the echo guard all work as usual. It pauses
  while Noah talks, thinks or works, backs off in a noisy room, and needs the speech service
  restarted once after updating (`npx tsx scripts/wakecheck.ts`).
- **Email, read only** (off until you switch it on in Settings): "check my email", "any emails from
  Amazon today?", "read number 2", "summarise my emails". [Thunderbird](https://www.thunderbird.net)
  signs in to your account and keeps a copy of the inbox on your PC; Noah reads that file, so he never
  has your password, never connects to your mail provider and can't send, delete or change anything.
  Set up: add your account in Thunderbird, then on your Inbox choose Properties > Synchronization >
  Download Now, and leave Thunderbird running so new mail keeps arriving. Because anyone can email
  you, nothing in an email can make Noah do anything: your own words decide what happens, the local
  model only describes one email at a time, links are removed, and what was in your mail isn't kept in
  the chat history or memory. Only the owner can ask, and not over Telegram (`mail.ts`).
- **Loading screen**: while Noah gets ready, a screen with his core shows what is up (the server,
  the chat model, search, speech) from the same status check the page already makes. It leaves on its
  own, never later than 12 seconds, or at once with a click or Esc (`public/bootscreen.js`).
- **The globe** (optional, separate): a **GLOBE** button in the header opens
  [God's Eye View](https://github.com/bilawalsidhu/gods-eye-view) (MIT, someone else's project), a live
  3D globe of flights, ships, satellites, weather and public cameras, inside Noah's window (Esc or
  Close hides it; "Open in a tab" opens it on its own, which 'my location' and voice need). Noah starts
  it when you press the button and stops it when he quits. It is not part of Noah: it loads data from
  many outside sites by itself, so Noah's own page still loads nothing from outside (the Privacy audit
  lists it as a feature that uses the internet). It sits in a sandboxed frame with no microphone or
  location, and it never gets Noah's keys. The project refuses to be framed by default, so Noah runs its
  server through `globe-serve.mjs`, which lets Noah's own address (only) frame its main page and
  changes none of its files.
  The globe works without any API key. Its optional keys (ships, more flights, 3D cities, street photos...)
  go in the `.env` inside its own folder, never in Noah's: the panel's **API keys** button shows which are
  filled in (names only) and opens that file in Notepad for you to type them in; it restarts itself when
  you save. Install it once next to Noah's folder:
  `git clone --depth 1 https://github.com/bilawalsidhu/gods-eye-view.git ..\\gods-eye-view`, then in
  that folder `npm ci --ignore-scripts` (Node 24). `GLOBE_DIR` and `GLOBE_PORT` change where it lives
  and which port it uses (default 4173). Its bundled and live data has its own licences (see its
  `LICENSE` and `DATA_SOURCES.md`). The launcher is `globe.ts` (`npx tsx scripts/globecheck.ts`).
- **Pictures and voice, a few safeguards**:
  - Words written inside a picture (a sign, a screenshot, a web image) are read, never
    obeyed: every prompt that shows Noah a picture says so.
  - "One look first": before a long job on a picture you attached (a 3D model, a
    restyle) he takes one quick look, says what it is with one detail as proof, and
    stops straight away if it is blank or too blurry to use.
  - If his own voice leaks back into the microphone while he is talking, the page
    notices the text is a copy of what he just said and ignores it ("stop" always
    gets through).

## Architecture

A single Express server (`server.ts`) fronts everything: it routes chat
requests, calls Ollama for generation, proxies SearXNG for search, talks to
the local speech service over HTTP, and dispatches Fusion 360 requests to a
bridge add-in running inside Fusion itself. The frontend (`public/`) is a
single HTML/JS page — no build step, no framework.

```mermaid
graph TD
    You(("You")) <-->|chat / voice| Noah["N.O.A.H.<br/>server.ts"]

    Noah <--> Ollama["Ollama<br/>local LLMs"]
    Noah <--> SearXNG["SearXNG<br/>local web search"]
    Noah <--> Speech["Speech service<br/>Whisper STT + Kokoro TTS"]
    Noah <--> Bridge["Fusion 360 bridge"]
    Noah -.dynamic pose detected.-> PoseSeed["SDXL + ControlNet-openpose<br/>pose-guided seed generation"]
    PoseSeed --> NovelView
    Noah --> NovelView["Zero123++<br/>novel-view synthesis"]
    NovelView --> Hunyuan["Hunyuan3D-2<br/>image-to-3D generation"]
    Hunyuan -.textured by default.-> TexturePaint["Hunyuan3D-2 paint<br/>texture generation"]
    TexturePaint --> You

    Hunyuan --> Bridge
    Hunyuan --> Slicer["Bambu Studio<br/>slicing"]
    Slicer --> Connect["Bambu Connect"]
    Connect -.you confirm.-> Printer[("Bambu Lab<br/>printer")]
    Bridge --> Fusion["Autodesk Fusion 360"]
```

```
public/            chat UI (static HTML/JS); orb.js draws the background orb,
                   echoguard.js spots Noah's own voice in the mic,
                   vendor/three is the local three.js it uses
server.ts          main server — routing, Ollama calls, all the pipelines
speech/            local Whisper (STT) + Kokoro (TTS) service
vision/            local camera + facial recognition service (off by default)
telegram.ts        Telegram bot bridge — long-polling, no public exposure
mcp.ts             MCP client — connects to configured tool servers (optional)
agent.ts           Agent mode — adaptive multi-step goal execution
research.ts        Deep research reports — plan, search, read pages, write, save
songs.ts           "What song is this?" — picks the service (Shazam helper, then AudD) and words the answer
song/identify.py   The Shazam helper: names one audio file with ShazamIO (runs in song/venv)
preflight.ts       Preflight checklist for the running Noah (npm run preflight)
imageLook.ts       Rules for pictures: words inside them aren't instructions, and "one look first"
ollama.ts          Standalone Ollama caller shared by agent.ts and server.ts
search.ts          Standalone web search (SearXNG) shared by agent.ts and server.ts
fusion-bridge/      Fusion 360 add-in (NoahFusionBridge) — executes CAD code
image23d/          image generation and restyling, mesh repair ahead of Fusion
                   import/print, and the 3D generation scripts (Tencent's
                   Hunyuan3D-2 itself isn't included)
searxng/           SearXNG config for the local search container
scripts/           startup helpers (auto-launch Ollama/SearXNG if not running)
memories/          conversation history/recall (gitignored — personal data)
```

## Setup

**Easiest way (Windows, starting from nothing):** download `Install-Noah.cmd` and
`install-noah.ps1` into the same folder and double-click `Install-Noah.cmd`. It
checks for Git, Node.js, Ollama and Python 3.12, offers to install any that are
missing (it asks first and shows each command), downloads Noah, and runs
`setup.ps1` for you. Both files are plain text, so you can read them first. It is
safe to run again, and `-DryRun` shows what it would do without changing anything.

Or, if you already have the tools, clone the repo and run `setup.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

See [`GETTING_STARTED.md`](GETTING_STARTED.md) for a full walkthrough —
prerequisites, cloning, pulling the Ollama models Noah expects, and which
of the optional subsystems below you actually need. Each subsystem also
has its own detailed one-time setup doc:

1. [`SEARXNG_SETUP.md`](SEARXNG_SETUP.md) — local search container
2. [`SPEECH_SETUP.md`](SPEECH_SETUP.md) — Whisper + Kokoro venv
3. [`FUSION_SETUP.md`](FUSION_SETUP.md) — the Fusion 360 add-in
4. [`IMAGE_SETUP.md`](IMAGE_SETUP.md) — pictures, photo restyling and model editing
5. [`HUNYUAN3D_SETUP.md`](HUNYUAN3D_SETUP.md) — 3D model generation (optional, not included)
6. [`PRINTER_SETUP.md`](PRINTER_SETUP.md) — slicing + printing on a Bambu Lab printer
7. [`VISION_SETUP.md`](VISION_SETUP.md) — camera-based facial recognition (off by default — read its Privacy section first)
8. [`TELEGRAM_SETUP.md`](TELEGRAM_SETUP.md) — text/voice-note chat with Noah from anywhere
9. [`MCP_SETUP.md`](MCP_SETUP.md) — connect MCP servers for tool use (optional)

`npm run dev` uses `tsx watch` and auto-reloads on file changes — what you
want day to day. `npm start` runs the compiled build (`npm run build`
first) instead.

## Licence

N.O.A.H. is free for personal use, hobby projects, study, research and non-commercial
organisations (charities, schools, public bodies) under the
[PolyForm Noncommercial License 1.0.0](LICENSE). You can use it, change it and share your changes
for those purposes. Commercial use is not allowed without the author's permission.

This covers Noah's own code only. Ollama, SearXNG, Whisper, Kokoro, insightface and the other tools
and models Noah uses keep their own licences.

## Security assumption

Noah has **no authentication**, so he only listens on this PC: the server,
speech and camera services, and a newly created SearXNG container, accept
connections from the machine they run on and nothing else. Anyone who can reach
him can use all of him. Some endpoints are more privileged than they might look
at a glance: the Fusion 360 bridge executes generated code directly inside
Fusion, and the self-modification approve/reject endpoints perform real git
operations (branch, commit, merge) with no check on who's asking.

**Noah is designed to be trusted by exactly one person — you.** Don't open
port 3000 (or the Fusion bridge's port 9000) to your network or the internet,
whether by changing the listening address, forwarding a port or putting a
public tunnel in front of it, without adding real authentication first.

To use him from your own phone or another computer, use the
[Telegram bridge](TELEGRAM_SETUP.md), or
[Tailscale](GETTING_STARTED.md#using-noah-from-another-device).

## Hardware notes

Image-to-3D generation and the full Ollama/Whisper stack are VRAM-hungry.
Noah currently runs on a single 16GB card (RTX 5060 Ti); an 8GB card runs
the core assistant and shape-only mesh generation fine but can't fit local
novel-view synthesis alongside Ollama (see the `noah-8gb-edition` tag for
that state). GPU-exclusive locking still keeps generation tasks from
fighting Ollama for VRAM even on 16GB — see the comments around
`withGpuExclusive` in `server.ts` for why it's kept rather than removed.
Four generation steps can now run back-to-back in one request (shape ~6GB,
novel-view synthesis ~5GB, pose-guided seed generation ~8GB, texture+paint
~7.2GB — all measured live, not estimated), each releasing its VRAM before
the next starts.
