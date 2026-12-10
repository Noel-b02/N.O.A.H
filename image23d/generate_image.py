import sys

import torch
from diffusers import StableDiffusionXLPipeline

# Plain text-to-image SDXL generation, in the Hunyuan3D-2 venv. With
# enable_model_cpu_offload() it fits an 8GB card: measured with PyTorch
# capped at 6GB of a 16GB card, a 30-step 1024x1024 image peaked at ~5.6GB
# reserved and took ~50s. Noah runs it through withGpuExclusive, so Ollama
# and the speech service are out of the way while it does.
NEGATIVE_PROMPT = "blurry, deformed, extra limbs, missing limbs, watermark, text, cropped, worst quality"
NUM_INFERENCE_STEPS = 30

prompt = sys.argv[1]
output_path = sys.argv[2]

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16
)
pipe.enable_model_cpu_offload()

# Deliberately no manual_seed() here — this script's whole point is a fresh,
# varied picture per request, so a repeat "generate an image of a cat"
# giving back the identical image would be the bug, not the feature.
image = pipe(
    prompt,
    negative_prompt=NEGATIVE_PROMPT,
    num_inference_steps=NUM_INFERENCE_STEPS,
).images[0]

image.save(output_path)
