# 3D model generation (optional, not included)

**Noah doesn't come with 3D model generation.** It uses Tencent's
[Hunyuan3D 2.0](https://github.com/Tencent/Hunyuan3D-2), whose licence says it
**does not apply in the European Union, the United Kingdom or South Korea**,
so we don't distribute it.

- If you're in one of those places, you aren't licensed to use it. Skip this
  guide.
- If you're elsewhere, read [Tencent's licence](https://github.com/Tencent/Hunyuan3D-2/blob/main/LICENSE)
  yourself first. It has conditions beyond where you are, and it covers what
  you make with the model too.

Everything else in Noah works without it: chat, voice, pictures and simple
shapes in Fusion 360. Asked for a model of a real subject, Noah says this
part isn't installed.

With it, "a model of a fox" finds a reference photo and turns it into a mesh.
This edition makes the shape only, with no colour, which peaks at about 6GB of
graphics memory.

## 1. Get the code

First do `IMAGE_SETUP.md`. Then, from the repo root:

```bash
git clone https://github.com/Tencent/Hunyuan3D-2.git image23d/Hunyuan3D-2
image23d\venv\Scripts\activate
pip install -r image23d\Hunyuan3D-2\requirements.txt
pip install -e image23d\Hunyuan3D-2
```

The folder is git-ignored, so it stays yours. Restart Noah afterwards. This
guide was written against the version of Tencent's code from August 2026; a
newer one may differ.

## 2. First run downloads the model weights

The first shape-only generation call downloads `tencent/Hunyuan3D-2` from
Hugging Face — several GB, took roughly 30 minutes on a home connection when
this was set up. The multiview path (`run_multiview.py`) downloads a
*separate* multi-GB checkpoint from `tencent/Hunyuan3D-2mv` the first time
it's used, on top of that.

Hugging Face's newer "Xet" transfer backend has a well-documented stalling
bug on large files (confirmed directly — a multi-GB weight file hung
indefinitely at 0 bytes). `server.ts` already sets `HF_HUB_DISABLE_XET=1`
when launching these scripts to avoid it; if you ever run them standalone
outside of Noah, set that env var yourself too.

## 3. Verify it works standalone

```bash
image23d\venv\Scripts\python image23d\run_shape_only.py <path-to-an-image.jpg> output_test.obj
```

Should produce `output_test.obj`. Expect several minutes on the first run
(weight download + model load), much faster on subsequent runs once weights
are cached.

## How Noah uses it

`server.ts` spawns `run_shape_only.py` (single reference image) or
`run_multiview.py` (front/side/back, experimental — see
`IMAGE_GEN_ROADMAP.md`) as one-off child processes per request rather than as
a persistent service — this is a rarely-used, GPU-heavy step, and keeping it
out-of-process means it doesn't hold VRAM hostage from Ollama/Kokoro the
rest of the time. Runs under `withGpuExclusive` — see that function's
comment in `server.ts` for why Ollama gets paused/unloaded while this runs
on an 8GB card.

## Known limitations — read before relying on this

- **Whichever image SearXNG ranks first is what gets used** (single-image
  path) or **passes vision verification** (multiview path), with no human
  review in between — for an ambiguous or unusual subject, that can be the
  wrong picture entirely. If the result looks nothing like what you asked
  for, that's most likely why.
- **The output mesh has no real-world scale or unit information.** The
  model normalizes geometry into its own coordinate space, so the imported
  model can come in absurdly tiny or huge — use Fusion's Scale tool (or ask
  Noah for a specific size) after import.
- **Geometry and texture fidelity is rough** compared to a hand-modeled
  asset or a paid image-to-3D service — this trades quality for being
  free/local. Fine detail, thin features, and accurate proportions on
  complex subjects (a specific character's face, for example) are not
  reliable.
- **Shape-only means no color/texture** — the output is bare geometry. Fine
  for printing, not for anything needing surface color. See
  `IMAGE_GEN_ROADMAP.md` for the plan to change that.
- **Meaningfully slower than a single-pass reconstruction model** — this is
  a diffusion model doing iterative denoising, so expect noticeably longer
  generation time even once weights are cached.
- **VRAM is shared with Ollama and the speech service on an 8GB card.** If a
  generation fails with a CUDA out-of-memory error, close/pause other GPU
  work (Ollama's model can be unloaded with `ollama stop <model>`) and
  retry — `withGpuExclusive` handles this automatically for requests that
  go through Noah, but manual troubleshooting may still need it.
