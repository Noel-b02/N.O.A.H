# Getting started

A linear walkthrough from "just cloned this" to "chatting with Noah." Each
subsystem has its own detailed setup doc (linked below) — this page is the
order to do them in, plus the one step none of them cover: actually
installing Ollama and pulling the models Noah expects.

## Quick setup (Windows)

**Starting from nothing?** Download `Install-Noah.cmd` and `install-noah.ps1`
from this repo into one folder and double-click `Install-Noah.cmd`. It checks for
Git, Node.js, Ollama and Python 3.12, offers to install what's missing (asking
first, and showing each command), downloads Noah into `N.O.A.H` in your user
folder, and runs `setup.ps1` for you. Add `-DryRun` to see what it would do, or
`-Folder C:\Noah` to choose where he goes (keep him out of OneDrive).

**Already have the tools?** Install Node.js, [Ollama](https://ollama.com/download)
and, for voice or pictures, Python 3.12. Then:

```powershell
git clone https://github.com/Noel-b02/N.O.A.H.git
cd N.O.A.H
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script checks your PC and says which edition suits your graphics card, gets
chat working, then asks about voice, camera, web search, pictures and a desktop
shortcut. It's safe to run again, to add something you skipped or to repair a
half-finished install. Add `-DryRun` to see what it would do without changing
anything.

The rest of this page is the same steps by hand.

## What's required vs optional

Only **Ollama** is required to get a working chat assistant. Everything
else adds a capability on top:

| Subsystem | Required? | Adds |
|---|---|---|
| Ollama | **Yes** | Chat itself — nothing works without this |
| SearXNG | No | Web search, news, recall of past conversations |
| Speech service | No | Voice input/output |
| Fusion 360 bridge | No | CAD generation (parametric + image-to-3D) |
| Image generation | No | Pictures, photo restyling, editing 3D model files |
| Hunyuan3D-2 | No | The image-to-3D part of the above. **Not included** because of its licence |
| Bambu Lab printer | No | Slicing + printing a generated model, on top of Hunyuan3D-2 |
| Vision service | No | Camera-based facial recognition (off by default even once set up — see VISION_SETUP.md) |
| Telegram bot | No | Text/voice-note chat with Noah from anywhere, not just the local web UI — see TELEGRAM_SETUP.md |

If you just want to try the chat assistant, you can skip straight to
[Run it](#5-run-it) after step 2 below.

## 1. Prerequisites

- **Node.js** 20+ (built and tested on 24)
- **Python** 3.12 (each subsystem below gets its own separate venv)
- **[Ollama](https://ollama.com/download)** — install it, then confirm it
  works: `ollama --version`
- An **NVIDIA GPU** if you want any of the optional subsystems at a usable
  speed — CPU fallback exists for some pieces but is much slower. See
  "Hardware notes" in `README.md` for what's actually needed for what.
- **Docker Desktop**, only if you want SearXNG (web search)

## 2. Clone and install

```bash
git clone https://github.com/Noel-b02/N.O.A.H.git
cd N.O.A.H
npm install
cp .env.example .env
```

`.env`'s defaults work as-is for a local single-machine setup — you only
need to edit it if you're changing ports or running a subsystem on a
different machine.

## 3. Pull the Ollama models

Noah expects two specific models by default (configurable via
`OLLAMA_CHAT_MODEL`/`OLLAMA_CODE_MODEL` in `.env` if you want different
ones):

```bash
ollama pull qwen3.5:4b
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

For everyday chat Noah prefers `noah:4b`, which is qwen3.5:4b fine-tuned for
its background jobs (spotting things to remember, settings changes, search
follow-ups). It isn't on the Ollama registry. Build it with the steps in
`distill/Modelfile`; until then Noah uses `qwen3.5:4b` automatically.

The first is used for everyday chat, the second for more complex requests,
Fusion 360 code generation, and — if you set up Hunyuan3D-2 — verifying
image-to-3D reference photos. Both need to support vision input for the
image-related features to work; substitute accordingly if you use different
models. The third (~275MB, configurable via `OLLAMA_EMBEDDING_MODEL`) is for
document Q&A (attach a PDF/DOCX/text file in chat and ask questions about it)
and for searching past chats by meaning; without it, chat still works and past
chats are searched by word.

## 4. Optional subsystems

Set up whichever of these you want, in any order:

- [`SEARXNG_SETUP.md`](SEARXNG_SETUP.md) — web search, news, recall
- [`SPEECH_SETUP.md`](SPEECH_SETUP.md) — voice input/output
- [`VISION_SETUP.md`](VISION_SETUP.md) — camera-based facial recognition (read the Privacy section first)
- [`TELEGRAM_SETUP.md`](TELEGRAM_SETUP.md) — text/voice-note chat with Noah from anywhere
- [`FUSION_SETUP.md`](FUSION_SETUP.md) — CAD generation in Fusion 360
- [`IMAGE_SETUP.md`](IMAGE_SETUP.md) — pictures and photo restyling
  - [`HUNYUAN3D_SETUP.md`](HUNYUAN3D_SETUP.md) — "make me a model of X"
    requests. Not included: read why before you download it
    - [`PRINTER_SETUP.md`](PRINTER_SETUP.md) — needed on top of Hunyuan3D-2
      to actually slice and print a generated model on a Bambu Lab printer

## 5. Run it

```bash
npm run dev
```

This automatically starts Ollama and SearXNG if they aren't already
running (see `scripts/ensure-ollama.ts`/`ensure-searxng.ts`), then starts
the server at `http://localhost:3000`. Open that in a browser and send a
message — if Ollama's up and the models are pulled, that's a fully working
chat assistant already, independent of whichever optional pieces you did
or didn't set up.

Noah has no password, so it only answers on the PC it runs on. Other devices
on your network can't open it directly; see
[Using Noah from another device](#using-noah-from-another-device).

`npm run dev` uses `tsx watch` and auto-reloads on file changes, so it's
what you want for actually working on the project. `npm run build` then
`npm start` runs the compiled version instead.

### Windows tray launcher (optional)

If you'd rather not keep a terminal open, build the tray launcher once:

```powershell
powershell -File launcher\build.ps1
```

This produces `Noah.exe` in the repo root (it uses the C# compiler that ships
with Windows — nothing to install). Running it does what `npm run dev` does —
starts Ollama and SearXNG if needed, starts the server, and opens the UI once
it's ready — from a tray icon. The UI opens in its own standalone window
(Microsoft Edge's app mode with a dedicated profile, so no tabs/address bar
and its mic/camera permissions are separate from normal browsing). Closing
that window quits Noah, camera and all; minimise it to leave Noah running (so
Telegram messages still get answered). With "Start with Windows", Noah waits in
the tray until you open the window. Right-click the icon for Open / Open in
browser / View log / Restart / Start with Windows / Quit. Quitting shuts Noah
down the same way Ctrl+C does (archives the session, stops the speech and
vision services), and `Noah.exe --quit` asks a running copy to quit. Output
goes to `logs/noah.log`.
If Noah is already running (say, from a dev terminal), the launcher just
opens the UI instead of starting a second copy.

## Using Noah from another device

For messages and voice notes, the [Telegram bridge](TELEGRAM_SETUP.md) is
enough. To open Noah's own page on your phone or another computer, use
[Tailscale](https://tailscale.com), which makes a private, encrypted network
between your devices. It's free for personal use.

1. Install it on the PC that runs Noah, then sign in from its tray icon:

   ```powershell
   winget install --id Tailscale.Tailscale --exact
   ```

2. Install the Tailscale app on the other device and sign in to the same
   account.
3. In a new terminal on the PC, share Noah with your devices:

   ```powershell
   tailscale serve --bg 3000
   ```

   The first time, it may print a link to switch on Serve and HTTPS. Open it,
   approve, and leave **Funnel** off, as that would put Noah on the public
   internet. HTTPS lists your PC's Tailscale name in a public certificate log,
   so rename the machine first if the name includes anything personal.
4. With Tailscale switched on, open the `https://` address it prints on the
   other device.

Noah has to be running on the PC, so minimise its window rather than closing
it. Sharing stays on after a restart; `tailscale serve --https=443 off` stops
it.

Every device on your Tailscale network gets full access to Noah, including the
camera and approving changes. If other people are on that network, don't share
Noah this way.

## Troubleshooting

- **"fetch failed" errors in chat** — almost always Ollama not running or
  the model names in `.env` not matching what you pulled. Check
  `ollama list` against `OLLAMA_CHAT_MODEL`/`OLLAMA_CODE_MODEL`.
- **Ollama's tray app doesn't auto-start after a reboot** — this is a known
  bug in Ollama's own tray app (not this project), see the comment in
  `scripts/ensure-ollama.ts`. `npm run dev` already works around it by
  launching `ollama serve` directly.
- **First image-to-3D request takes forever** — first use of any local
  generative model downloads its weights from Hugging Face (several GB) —
  this is a one-time cost per model, see `HUNYUAN3D_SETUP.md`.
- **CUDA out-of-memory errors** — see "Hardware notes" in `README.md`.
  This project currently runs on a 16GB card — the earlier 8GB-constrained
  state is preserved at the `noah-8gb-edition` tag if you're on smaller
  hardware. Some things genuinely need more than 16GB too, and are labeled
  as such in their setup docs.
