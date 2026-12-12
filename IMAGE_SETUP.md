# Image setup (one-time)

Lets Noah make pictures ("generate an image of a fox in the snow"), restyle a
photo you attach, and work on 3D model files (scale, mirror, simplify,
repair). It runs locally on your graphics card. 3D model *generation* is
separate — see `HUNYUAN3D_SETUP.md`.

## 1. Create the environment

From the repo root:

```bash
python -m venv image23d\venv
image23d\venv\Scripts\activate
pip install --upgrade pip setuptools
```

Install PyTorch with CUDA support first (the plain `torch` PyPI wheel is
CPU-only). Match this to your driver's CUDA support:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r image23d\requirements.txt
```

Noah looks for `image23d\venv`. An older install with the environment inside
`image23d\Hunyuan3D-2\venv` is still found, so there's nothing to move.

## 2. First use downloads the models

- **Pictures and photo restyling:** `stabilityai/stable-diffusion-xl-base-1.0`
  (~14GB).
- **Dynamic poses** (used by 3D generation): also
  `thibaud/controlnet-openpose-sdxl-1.0` (~2.4GB).

Each model has its own licence on Hugging Face; read it before you use it.

SDXL peaks at about 8GB of graphics memory, 16–25 seconds a picture once the
weights are downloaded. Noah unloads other models while it runs.

## 3. Check it works

```bash
image23d\venv\Scripts\python image23d\generate_image.py "a fox in the snow" test.png
```

This should write `test.png`.
