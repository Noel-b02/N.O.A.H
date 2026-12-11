# Speech service setup (one-time)

The speech service (`speech/server.py`) handles voice input (Whisper) and voice output (Kokoro TTS). Requires Python 3.12.

1. Create and activate a virtual environment in `speech/`:

   ```bash
   cd speech
   python -m venv venv
   ```

   Windows: `venv\Scripts\activate` — macOS/Linux: `source venv/bin/activate`

2. Install torch **first, separately**, before anything else in `requirements.txt`. Do not skip this or install it alongside the rest of the file — `torch` is published under the same package name on both plain PyPI (CPU-only) and PyTorch's own index (CUDA-enabled), and mixing a CUDA `--index-url` into a normal `pip install -r requirements.txt` run is unreliable: pip's resolver can silently end up with either build depending on install order, so you can "successfully" install and still end up CPU-only with no error telling you so.

   **If you have an NVIDIA GPU** (recommended — Kokoro runs noticeably faster):

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu130
   ```

   Check your driver supports CUDA 13.x first with `nvidia-smi` (look for the CUDA version in the header). If it's older, use the matching build from the index list at https://download.pytorch.org/whl/torch/ instead (e.g. `cu126`, `cu121`).

   **CPU only / no NVIDIA GPU:**

   ```bash
   pip install torch
   ```

3. Install everything else:

   ```bash
   pip install -r requirements.txt
   ```

4. Verify GPU acceleration actually took (if applicable):

   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

   This must print `True` for `KOKORO_USE_GPU=true` (in `speech/.env`) to actually do anything — if it prints `False`, Kokoro silently falls back to CPU with no error, it's just slower.

Once installed, `server.ts` auto-starts this service itself (see `startSpeechService()`) — there's no separate "run the speech service" step.

## Voice recognition (optional)

Noah can tell who is speaking. It is off until you download one small model
(26.5 MB, WeSpeaker ResNet34 trained on VoxCeleb2, CC-BY-4.0); speech-to-text
and Noah's voice work either way.

```powershell
speech\venv\Scripts\python.exe speech\download_speaker_model.py
```

Then restart the speech service. It runs on the CPU (onnxruntime, already
installed with Whisper), about half a second per recording, and needs no extra
packages.

- **Teach it:** say or type "learn my voice", then hold the mic and talk for
  about 20 seconds. "Learn Sam's voice" works the same for someone else. "Forget
  my voice" and "whose voices do you know?" do what they say.
- **It also learns by itself:** when you talk to Noah and the camera sees exactly
  one person, and knows who they are, the recording is added to that person's
  voice. It's refused if the voice doesn't fit (it sounds like someone else, or
  nothing like the person already learned), so a TV or someone off-camera can't
  teach him the wrong voice. Needs the camera on; see `VISION_SETUP.md`.
- **What it's used for:** Noah knows who asked, speaks to a recognised guest
  rather than to you, and uses a recognised voice to work out who "my face"
  means when the camera can't tell. It is for convenience, not security: a
  recording of your voice can fool it, so nothing is locked behind it.
- **Privacy:** only a list of 256 numbers per recording is kept
  (`speech/voiceprints.json`, git-ignored), never the audio, and the file stays on
  this PC. Telegram voice notes are never matched or learned from.
- **Tuning:** every recording logs its scores (`[speech] Voice: best=...`).
  `VOICE_MATCH_THRESHOLD` (default 0.45) and `VOICE_MATCH_MARGIN` (0.08) in
  `speech/.env` set how sure it has to be.
