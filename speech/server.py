import io
import os
import tempfile
import time
import uuid
from collections import OrderedDict
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

import av
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from kokoro import KPipeline

from voiceprint import SAMPLE_RATE, SpeakerModel, VoiceprintStore

load_dotenv()

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
# "or", not a default argument: the example .env leaves this blank.
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE") or (
    "int8" if WHISPER_DEVICE == "cpu" else "float16"
)

KOKORO_LANG_CODE = os.environ.get("KOKORO_LANG_CODE", "b")
KOKORO_VOICE = os.environ.get("KOKORO_VOICE", "bm_george")
KOKORO_SPEED = float(os.environ.get("KOKORO_SPEED", "1.0"))
KOKORO_USE_GPU = os.environ.get("KOKORO_USE_GPU", "false").lower() == "true"
KOKORO_SAMPLE_RATE = 24000

# Kokoro/torch pick up a GPU automatically if one is visible. Hiding it via
# CUDA_VISIBLE_DEVICES is a blunt but reliable way to force CPU regardless of
# which internal API Kokoro uses to pick its device.
if not KOKORO_USE_GPU:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

app = FastAPI(title="N.O.A.H. Speech Service")

# --- Who's speaking (see voiceprint.py) ---
# Off unless the speaker model has been downloaded (download_speaker_model.py);
# speech-to-text and Noah's voice work either way.
_HERE = os.path.dirname(os.path.abspath(__file__))
SPEAKER_MODEL_PATH = os.environ.get("SPEAKER_MODEL", os.path.join(_HERE, "models", "voxceleb_resnet34_LM.onnx"))
VOICEPRINTS_PATH = os.environ.get("VOICEPRINTS_FILE", os.path.join(_HERE, "voiceprints.json"))
# Cosine similarity needed to call a voice someone's, and how far ahead of the
# runner-up it must be. Scores are logged with every clip so these can be tuned
# from real use rather than guessed.
VOICE_MATCH_THRESHOLD = float(os.environ.get("VOICE_MATCH_THRESHOLD", "0.45"))
VOICE_MATCH_MARGIN = float(os.environ.get("VOICE_MATCH_MARGIN", "0.08"))
VOICE_MIN_SECONDS = 1.2          # shorter than this says too little about who's talking
VOICE_LEARN_MIN_SECONDS = 2.0    # ...and learning from it needs a bit more
VOICE_LEARN_FLOOR = 0.35         # once someone has 3+ samples, a new one has to sound like them
VOICE_CAMERA_LEARN_GAP = 20.0    # seconds between samples learned from the camera, per person
VOICE_ENROL_CONFLICT = 0.70      # teaching Noah a voice that is almost exactly someone else's is a slip

speaker_model = None
voiceprints = None
if os.path.exists(SPEAKER_MODEL_PATH):
    try:
        speaker_model = SpeakerModel(SPEAKER_MODEL_PATH)
        voiceprints = VoiceprintStore(VOICEPRINTS_PATH)
        print(f"[speech] Speaker model loaded — {len(voiceprints.people())} voice(s) known.")
    except Exception as e:
        print(f"[speech] Speaker model failed to load ({e}) — voice recognition is off.")
else:
    print(f"[speech] No speaker model at {SPEAKER_MODEL_PATH} — voice recognition is off (run download_speaker_model.py).")

# Voiceprints of the last few clips, so Noah can say "that clip was Noel" a moment
# later without the audio being sent again (or kept). Numbers only, in memory.
_clips: "OrderedDict[str, dict]" = OrderedDict()
_CLIP_KEEP_SECONDS = 15 * 60
_CLIP_KEEP_COUNT = 30

print(f"[speech] Loading Whisper '{WHISPER_MODEL_SIZE}' on {WHISPER_DEVICE} ({WHISPER_COMPUTE_TYPE})...")
whisper_model = WhisperModel(
    WHISPER_MODEL_SIZE,
    device=WHISPER_DEVICE,
    compute_type=WHISPER_COMPUTE_TYPE,
)
print("[speech] Whisper model loaded.")

print(f"[speech] Loading Kokoro (lang_code={KOKORO_LANG_CODE}, voice={KOKORO_VOICE}, gpu={KOKORO_USE_GPU})...")
kokoro_pipeline = KPipeline(lang_code=KOKORO_LANG_CODE)
print("[speech] Kokoro pipeline loaded.")

# English Kokoro voices selectable from Noah's Settings panel. A voice's first
# letter is its accent ('b' British, 'a' American), which picks the
# pronunciation pipeline; the second is f/m. Kept as an explicit allow-list
# so /speak can't be asked to fetch arbitrary files from the voice repo.
# Voices not used before are downloaded by Kokoro on first use (~0.5MB each).
KOKORO_VOICES = [
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
]
KOKORO_MIN_SPEED, KOKORO_MAX_SPEED = 0.5, 2.0

# One pronunciation pipeline per accent, all sharing the single loaded model
# (a second KModel would double memory for no benefit).
_pipelines = {KOKORO_LANG_CODE: kokoro_pipeline}


def get_pipeline(voice: str) -> KPipeline:
    lang = voice[0]
    if lang not in _pipelines:
        print(f"[speech] Creating Kokoro pipeline for lang_code={lang} (shares the loaded model)...")
        _pipelines[lang] = KPipeline(lang_code=lang, model=kokoro_pipeline.model)
    return _pipelines[lang]

print("[speech] Warming up Kokoro...")
try:
    _warmup_generator = kokoro_pipeline("hi", voice=KOKORO_VOICE, speed=KOKORO_SPEED)
    for _ in _warmup_generator:
        pass
    print("[speech] Kokoro warmup complete.")
except Exception as e:
    print(f"[speech] Kokoro warmup failed (non-fatal, first real request will be slower): {e}")


class SpeakRequest(BaseModel):
    text: str
    # "wav" (default, existing web UI behavior, untouched) or "ogg" — Ogg
    # container / Opus codec, the specific format Telegram's sendVoice API
    # requires for a real voice-message bubble (a WAV would need the
    # separate sendAudio API instead, losing that UX). Confirmed live via a
    # real encode-then-decode round trip before relying on it.
    format: str = "wav"
    # Optional per-request overrides (Noah's Settings panel). Omitted = the
    # KOKORO_VOICE / KOKORO_SPEED defaults from the environment.
    voice: Optional[str] = None
    speed: Optional[float] = None


def _voiced_seconds(audio) -> float:
    """Seconds of actual sound in the clip: 10 ms steps within 20 dB of the loudest.
    Whisper's segments include the quiet around a word (a bare "yes" can come back
    as a two-second segment), which would make a one-word clip look long enough."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < 400:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    return float((rms > max(rms.max() * 0.1, 0.003)).sum()) * 0.01


def _who_spoke(audio, seconds: float) -> Optional[dict]:
    """Voiceprint the clip, match it, and remember it as a clip Noah can learn from."""
    if speaker_model is None or seconds < VOICE_MIN_SECONDS:
        return None
    emb = speaker_model.embed(audio)
    if emb is None:
        return None
    name, score, second_name, second_score = voiceprints.identify(emb)
    confident = name is not None and score >= VOICE_MATCH_THRESHOLD and score - second_score >= VOICE_MATCH_MARGIN
    now = time.time()
    for key in [k for k, c in _clips.items() if now - c["at"] > _CLIP_KEEP_SECONDS]:
        del _clips[key]
    while len(_clips) >= _CLIP_KEEP_COUNT:
        _clips.popitem(last=False)
    clip_id = uuid.uuid4().hex[:12]
    _clips[clip_id] = {"emb": emb, "seconds": seconds, "at": now}
    print(f"[speech] Voice: best={name} {score:.2f} second={second_name} {second_score:.2f} "
          f"-> {name if confident else 'nobody sure'} ({seconds:.1f}s)")
    return {
        "clip_id": clip_id,
        "name": name if confident else None,
        "score": round(score, 3),
        "best": name,
        "seconds": round(seconds, 1),
        "known_voices": len(voiceprints.people()),
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"

    audio_bytes = await file.read()

    # A valid webm/opus recording of real speech is never this small — this
    # usually means the mic button was tapped rather than held, producing an
    # empty or header-only file that ffmpeg can't decode. Fail clearly here
    # instead of letting Whisper throw an "End of file" decoder error.
    if len(audio_bytes) < 1000:
        raise HTTPException(
            status_code=400,
            detail="Recording too short or empty — hold the mic button longer while speaking."
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        audio = decode_audio(tmp_path, sampling_rate=SAMPLE_RATE)
        segments, info = whisper_model.transcribe(audio, beam_size=5)
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()

        # Who spoke: only the stretch with speech in it, and only if there was
        # enough of it. Never allowed to fail the transcription itself.
        speaker = None
        if segments and speaker_model is not None:
            try:
                start = max(0.0, min(s.start for s in segments))
                end = max(s.end for s in segments)
                clip = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
                spoken = min(sum(s.end - s.start for s in segments), _voiced_seconds(clip))
                speaker = _who_spoke(clip, spoken)
            except Exception as e:
                print(f"[speech] Voice recognition failed on this clip (non-fatal): {e}")

        return {"text": text, "language": info.language, "speaker": speaker}
    except Exception as e:
        # Decoder failures (corrupt/empty audio) land here too, as a fallback
        # for anything the size check above didn't catch.
        raise HTTPException(
            status_code=400,
            detail="Could not decode the recorded audio. Try recording again."
        ) from e
    finally:
        os.remove(tmp_path)


# Wake word ("Noah"): the page sends a short burst of speech it heard in the room and asks what the words
# were. This is only for spotting the name, so it is the cheap version: one pass, no voiceprint, nothing
# remembered, and the audio is deleted as soon as it has been read. A burst that does contain the name is
# sent again through /transcribe, which does the careful pass and the usual voice recognition.
WAKE_MAX_SECONDS = 10.0
WAKE_LANGUAGE = os.environ.get("WAKE_LANGUAGE", "en") or None


@app.post("/wake")
async def wake(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    if len(audio_bytes) < 1000 or len(audio_bytes) > 2_000_000:
        return {"text": ""}

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        audio = decode_audio(tmp_path, sampling_rate=SAMPLE_RATE)
        audio = audio[: int(WAKE_MAX_SECONDS * SAMPLE_RATE)]
        if _voiced_seconds(audio) < 0.2:
            return {"text": ""}
        segments, _info = whisper_model.transcribe(
            audio, beam_size=1, language=WAKE_LANGUAGE, vad_filter=True,
            condition_on_previous_text=False, without_timestamps=True,
        )
        return {"text": " ".join(s.text.strip() for s in segments).strip()}
    except Exception as e:
        print(f"[speech] Wake check failed on a clip (non-fatal): {e}")
        return {"text": ""}
    finally:
        os.remove(tmp_path)


class LearnRequest(BaseModel):
    clip_id: str
    name: str
    # "enrol": the person was asked to talk ("learn my voice").
    # "camera": picked up while the camera saw exactly them — held to a
    # stricter standard, since nobody vouched for the clip but the camera.
    source: str = "enrol"


@app.post("/voiceprints/learn")
async def learn_voice(req: LearnRequest):
    if speaker_model is None:
        raise HTTPException(status_code=503, detail="Voice recognition isn't set up (the speaker model isn't downloaded).")
    if req.source not in ("enrol", "camera"):
        raise HTTPException(status_code=400, detail="source must be 'enrol' or 'camera'.")
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required.")
    clip = _clips.get(req.clip_id)
    if clip is None:
        return {"learned": False, "reason": "That clip is no longer available."}

    emb, seconds = clip["emb"], clip["seconds"]
    minimum = VOICE_LEARN_MIN_SECONDS if req.source == "camera" else VOICE_MIN_SECONDS
    if seconds < minimum:
        return {"learned": False, "reason": "too short"}

    best, best_score, _, _ = voiceprints.identify(emb)
    if best is not None and best.lower() != name.lower():
        limit = VOICE_ENROL_CONFLICT if req.source == "enrol" else VOICE_MATCH_THRESHOLD
        if best_score >= limit:
            return {"learned": False, "reason": f"sounds like {best}", "score": round(best_score, 3), "sounds_like": best}

    if req.source == "camera":
        own = voiceprints.score_against(name, emb)
        existing = next((p for p in voiceprints.people() if p["name"].lower() == name.lower()), None)
        if existing and existing["samples"] >= 3 and own is not None and own < VOICE_LEARN_FLOOR:
            return {"learned": False, "reason": f"doesn't sound like {name}", "score": round(own, 3)}
        if time.time() - voiceprints.last_added(name, "camera") < VOICE_CAMERA_LEARN_GAP:
            return {"learned": False, "reason": "just learned one"}

    count = voiceprints.add(name, emb, req.source, seconds)
    print(f"[speech] Voiceprint added for {name} ({req.source}, {seconds:.1f}s) — {count} sample(s).")
    return {"learned": True, "samples": count, "name": voiceprints.canonical(name)}


@app.get("/voiceprints")
async def list_voiceprints():
    return {"available": speaker_model is not None, "people": voiceprints.people() if voiceprints else []}


@app.delete("/voiceprints/{name}")
async def forget_voiceprint(name: str):
    if voiceprints is None:
        raise HTTPException(status_code=503, detail="Voice recognition isn't set up (the speaker model isn't downloaded).")
    return {"forgotten": voiceprints.forget(name)}


@app.post("/speak")
async def speak(req: SpeakRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    voice = req.voice or KOKORO_VOICE
    if voice not in KOKORO_VOICES and voice != KOKORO_VOICE:
        raise HTTPException(status_code=400, detail=f"Unknown voice '{voice}'.")
    speed = KOKORO_SPEED if req.speed is None else min(KOKORO_MAX_SPEED, max(KOKORO_MIN_SPEED, req.speed))

    try:
        # Kokoro splits long text into chunks and yields (graphemes, phonemes,
        # audio) per chunk — concatenate them into one continuous clip.
        generator = get_pipeline(voice)(text, voice=voice, speed=speed)
        audio_chunks = [audio for _, _, audio in generator]

        if not audio_chunks:
            raise HTTPException(status_code=500, detail="Kokoro produced no audio for this text.")

        full_audio = np.concatenate(audio_chunks)

        if req.format == "ogg":
            buffer = io.BytesIO()
            container = av.open(buffer, mode="w", format="ogg")
            # layout="mono" must be passed explicitly on both the stream and
            # the frame — confirmed live that omitting it silently produces
            # a stereo encode instead of erroring, which would double the
            # file size and desync duration for no benefit (Kokoro's output
            # is mono).
            stream = container.add_stream("libopus", rate=KOKORO_SAMPLE_RATE, layout="mono")
            audio_f32 = np.ascontiguousarray(full_audio, dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(audio_f32.reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = KOKORO_SAMPLE_RATE
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):  # flush — required, or trailing packets are silently dropped
                container.mux(packet)
            container.close()
            return Response(content=buffer.getvalue(), media_type="audio/ogg")

        buffer = io.BytesIO()
        sf.write(buffer, full_audio, KOKORO_SAMPLE_RATE, format="WAV")
        return Response(content=buffer.getvalue(), media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/voices")
async def voices():
    return {
        "voices": KOKORO_VOICES,
        "default_voice": KOKORO_VOICE,
        "default_speed": KOKORO_SPEED,
        "min_speed": KOKORO_MIN_SPEED,
        "max_speed": KOKORO_MAX_SPEED,
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "whisper_model": WHISPER_MODEL_SIZE,
        "whisper_device": WHISPER_DEVICE,
        "kokoro_lang_code": KOKORO_LANG_CODE,
        "kokoro_voice": KOKORO_VOICE,
        "speaker_model": speaker_model is not None,
        "voices_known": len(voiceprints.people()) if voiceprints else 0,
    }