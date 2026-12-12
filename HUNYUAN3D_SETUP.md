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

With it, "a model of a fox" finds a reference photo and turns it into a mesh
(and, with section 6, colours it). Shape generation peaks at about 6GB of
graphics memory; colouring at about 7.2GB.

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

## 4. Novel-view synthesis (multiview reference generation)

`image23d/generate_novel_views.py` generates the "left" and "back" views
for the multiview pipeline from one seed photo, via
[Zero123++ v1.2](https://huggingface.co/sudo-ai/zero123plus-v1.2) — see
`IMAGE_GEN_ROADMAP.md` for the full design. No separate venv: it reuses
the image environment.

First run downloads `sudo-ai/zero123plus-v1.2`'s weights plus the
`sudo-ai/zero123plus-pipeline` community pipeline code from Hugging Face —
loading it executes that code (`trust_remote_code=True`), same trust
category as any other model downloaded here, but worth knowing it's not
just weights. Verify it works standalone the same way as step 3:

```bash
image23d\venv\Scripts\python image23d\generate_novel_views.py <path-to-an-image.jpg> left_test.jpg back_test.jpg
```

Should produce two output images. Inspect them by eye — a correct result
looks like plausible rotated views of the same subject, same art style and
pose family as the input.

## 5. Pose-guided seed generation (dynamic-pose fix)

`image23d/generate_pose_seed.py` replaces a search-sourced photo caught
mid-action (limbs overlapping/occluded/foreshortened — passes subject-match
verification but reliably wrecks the downstream mesh) with a cleanly
generated neutral-pose image, when the request reads as a dynamic/action
pose. See `IMAGE_GEN_ROADMAP.md` for the full design and why SDXL +
ControlNet-openpose was chosen over the originally-planned Z-Image-Turbo.
It runs in the image environment too.

First run downloads `stabilityai/stable-diffusion-xl-base-1.0` (~7GB) and
`thibaud/controlnet-openpose-sdxl-1.0` (~2.4GB, an older `.bin`-format
checkpoint — diffusers falls back to it automatically with a benign
warning, no `.safetensors` file exists in that repo). Verify it works
standalone:

```bash
image23d\venv\Scripts\python image23d\generate_pose_seed.py "spiderman, red and blue spandex suit with black web pattern, standing in a neutral pose, isolated on a plain white background" pose_test.jpg
```

Should produce one output image: a full-body figure in a clean, neutral
standing pose matching `image23d/assets/canonical_pose.png`'s skeleton.
Confirmed live: ~8GB peak VRAM, 16-25s per generation once weights are
cached, with `enable_model_cpu_offload()` (already set up in the script).

### One-time canonical pose asset

`image23d/assets/canonical_pose.png` (committed to the repo) is a static
OpenPose-style skeleton image, used as fixed ControlNet conditioning for
every pose-guided generation — never extracted live from a search photo,
since that would reintroduce the exact pose-reliability problem this
feature exists to remove. It was made once via
`image23d/tools/make_canonical_pose_asset.py`, which:

1. Generates a source photo of a person in a clean, neutral, front-facing
   standing pose using plain SDXL text-to-image (no ControlNet) — avoids
   any licensing question around a sourced stock photo, and is fully
   reproducible from the script alone.
2. Runs [`rtmlib`](https://github.com/Tramac/rtmlib)'s whole-body pose
   estimator (RTMPose/DWPose-based, no `mmcv`/`mmdet`/`mmpose` dependency
   chain — just `numpy`/`opencv`/`onnxruntime`) against that photo and
   renders an OpenPose-style colored skeleton on a blank canvas.

To remake it, run `venv\Scripts\python tools\make_canonical_pose_asset.py`
from `image23d/`.

## 6. Colour: the texture pipeline (native extension compilation)

`image23d/Hunyuan3D-2/hy3dgen/texgen/` ships Tencent's own complete
`Hunyuan3DPaintPipeline` — which needs two native
extensions compiled once. Both need a **VS Developer Command
Prompt** (or `vcvarsall.bat x64` sourced first) so `nvcc`/`cl.exe` can find
each other — confirmed directly, `cl.exe` is not on an ordinary shell's
PATH by default even with VS Build Tools installed.

**`custom_rasterizer`** (CUDA, hard requirement — `Hunyuan3DPaintPipeline`
unconditionally imports it, no fallback):

```bat
image23d\venv\Scripts\activate
cd image23d\Hunyuan3D-2
set DISTUTILS_USE_SDK=1
cd hy3dgen\texgen\custom_rasterizer
python setup.py install
```

`DISTUTILS_USE_SDK=1` is required — without it, torch's build system
refuses to proceed when it detects an already-activated VC environment.
On CUDA 13.x specifically, compilation may also fail with `error C1189:
MSVC/cl.exe with traditional preprocessor is used` — add this to the `CUDAExtension(...)` call
in `custom_rasterizer/setup.py` and build again:

```python
extra_compile_args={'cxx': ['/Zc:preprocessor'],
                    'nvcc': ['-Xcompiler', '/Zc:preprocessor']}
```

**`differentiable_renderer`** (plain C++, not a hard blocker — a
pure-Python/NumPy fallback for the same functions already exists in
`mesh_processor.py`, used automatically if the compiled version is
absent; still worth building for speed):

```bat
cd image23d\Hunyuan3D-2\hy3dgen\texgen\differentiable_renderer
python setup.py install
```

**Verify both**, from an *ordinary* shell (not the VS prompt) — but
`import torch` first, or the `custom_rasterizer_kernel` import will fail
with a misleading `DLL load failed` error (confirmed directly: torch adds
its own DLL search path on import, which the extension's dependencies
need; this isn't a real problem, just an artifact of testing the import in
isolation — the real pipeline always imports torch first):

```bat
..\venv\Scripts\python -c "import torch; import custom_rasterizer_kernel; import custom_rasterizer; print('custom_rasterizer OK')"
..\venv\Scripts\python -c "import mesh_processor; print('mesh_processor OK')"
```

Also confirmed live: `hy3dgen/texgen/utils/multiview_utils.py`'s internal
`DiffusionPipeline.from_pretrained(..., custom_pipeline=...)` call needs
`trust_remote_code=True` on the diffusers version installed here (this
file predates that requirement): add it to that call. It runs code that
comes with the model, the same as Zero123++'s community pipeline.

First real run downloads `hunyuan3d-paint-v2-0-turbo` and
`hunyuan3d-delight-v2-0` — confirmed live at ~26 minutes combined on this
connection, on top of the shape weights already cached. Verify it works
standalone — takes one or more reference images (mesh path and output path
first, then every image; `server.ts` passes the front seed plus left/back
novel views when available, confirmed live as a real texture-quality
improvement over front-only):

```bash
image23d\venv\Scripts\python image23d\run_texture_paint.py <repaired-mesh.obj> output_test.glb <reference-image.jpg> [left.jpg] [back.jpg]
```

Should produce a textured `output_test.glb` — open it in any glTF viewer
and confirm real color/costume detail, not a blank or garbled texture.
Confirmed live: ~7.2GB peak VRAM, ~130-165s per generation once weights
are cached, with `enable_model_cpu_offload()` (already set up in the
script). Meshes over 500K faces are automatically simplified to 300K
first (`trimesh.simplify_quadric_decimation`) — confirmed live as a real,
necessary fix: an unusually complex ~1.7M-face mesh stalled the UV-unwrap
step for 30+ minutes before this cap was added; capped meshes complete in
~130s with no visible quality loss.

## How Noah uses it

`server.ts` spawns `run_shape_only.py` (single reference image),
`generate_pose_seed.py` (only when a dynamic pose is detected — see
`IMAGE_GEN_ROADMAP.md`), `generate_novel_views.py` + `run_multiview.py`
(single seed image, two angle views generated from it), and
`run_texture_paint.py` (default-on, opt out with "shape only" / "no
texture" phrasing — see `IMAGE_GEN_ROADMAP.md`), as one-off child
processes per request rather than as a persistent service — this is a
rarely-used, GPU-heavy step, and keeping it out-of-process means it doesn't
hold VRAM hostage from Ollama/Kokoro the rest of the time. Runs under
`withGpuExclusive` — see that function's comment in `server.ts` for why
Ollama gets paused while these run (speech too, but only if .env puts it on
the GPU — by default it runs on the CPU and keeps working).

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
- **Geometry fidelity is rough** compared to a hand-modeled asset or a paid
  image-to-3D service — confirmed directly via live inspection: hands come
  out as blobby mittens (no individual fingers), faces are essentially
  featureless. This is a real, known ceiling of this model generation
  (Hunyuan3D-2, aka "2.0") specifically — Hunyuan3D-2.5, which is
  specifically trained to fix this, has no public weights and isn't usable
  locally; Hunyuan3D-2.1 was evaluated and rejected as needing ~21-29GB
  VRAM, more than this 16GB card has. Texture quality is now good (see
  below); shape/geometry quality is not, and that gap isn't closing without
  a model generation this project can't currently run.
- **Texture generation is default-on, with an automatic fallback to bare
  geometry on any failure** (native extension not compiled on a given
  machine, model download failure, CUDA OOM, timeout) — never blocks a
  request that would have succeeded before this feature existed. Opt out
  explicitly with phrasing like "shape only" / "no texture" / "don't paint
  it" if you want the older, faster untextured path. One known cosmetic
  gap, confirmed live: small, isolated mesh regions (e.g. one foot on an
  otherwise fully-textured figure) can occasionally come out untextured —
  a texture-baking/inpainting edge case, not a functional failure.
- **Meaningfully slower than a single-pass reconstruction model** — this is
  a diffusion model doing iterative denoising, so expect noticeably longer
  generation time even once weights are cached.
- **VRAM is shared with Ollama and the speech service.** If a generation
  fails with a CUDA out-of-memory error, close/pause other GPU work
  (Ollama's model can be unloaded with `ollama stop <model>`) and retry —
  `withGpuExclusive` handles this automatically for requests that go
  through Noah, but manual troubleshooting may still need it.
- **Pose-guided generation only helps humanoid subjects.** The fixed
  canonical pose skeleton is a human pose — a non-humanoid dynamic subject
  ("a dragon flying") isn't helped by this feature, and can still produce
  the original detached-limb failure. Attached images and pasted URLs are
  never pose-corrected either (they're the user's own real object) — a
  user-supplied photo in a dynamic pose can still hit the same failure
  mode this feature otherwise fixes for search-sourced photos.
