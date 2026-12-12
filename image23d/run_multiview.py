import os
import sys
from PIL import Image
# Tencent's Hunyuan3D-2 code isn't part of this repo (see HUNYUAN3D_SETUP.md);
# it's found in the folder you download it to.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Hunyuan3D-2"))

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

# Multiview variant of run_shape_only.py — takes three separately-sourced
# angle photos instead of one, per Tencent's own examples/shape_gen_multiview.py.
# Same background-removal fix applies here (checking image.mode == 'RGB' after
# an unconditional convert("RGBA") can never be true, so run rembg first).
front_path, left_path, back_path, output_path = sys.argv[1:5]

images = {"front": front_path, "left": left_path, "back": back_path}
rembg = BackgroundRemover()
for key, p in images.items():
    image = Image.open(p).convert("RGB")
    images[key] = rembg(image)

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv", variant="fp16"
)
# num_chunks=20000 instead of the pipeline's default 8000 — a finer
# marching-cubes extraction pass, per Tencent's own multiview example.
# Costs more extraction time, not more VRAM or generation time, so it's a
# free-ish quality knob.
# octree_resolution=512 (max supported, default 384) — this is the actual
# generative model's internal spatial resolution, not post-processing, so
# it's the real lever for raw geometric detail. Left at the conservative
# default under the 8GB constraint; bumped now that there's real VRAM
# headroom.
# num_inference_steps=50 — Tencent's own example scripts pass this
# explicitly rather than relying on the pipeline's undocumented default;
# untried until now, added as a free-ish quality knob alongside the above.
mesh = pipeline(image=images, num_chunks=20000, octree_resolution=512, num_inference_steps=50)[0]
mesh.export(output_path)
