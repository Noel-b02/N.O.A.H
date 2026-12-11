"""Who's speaking: turns a voice clip into a 256-number "voiceprint" and
compares it with the ones Noah has learned.

Model: WeSpeaker ResNet34 (VoxCeleb), run with onnxruntime on the CPU —
see download_speaker_model.py. No torchaudio: the 80-band filterbank
features it expects are computed here with numpy, following Kaldi's recipe
(25 ms frames every 10 ms, Hamming window, 0.97 pre-emphasis, mean-subtracted).

Only these numbers are kept (speech/voiceprints.json) — never the audio.
"""

import json
import os
import tempfile
import threading
import time
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000
_FRAME_LEN = 400      # 25 ms
_FRAME_SHIFT = 160    # 10 ms
_FFT_SIZE = 512
_NUM_MEL = 80
_MIN_SAMPLES = _FRAME_LEN + _FRAME_SHIFT * 20  # too short to say anything about
_MAX_SECONDS = 12     # a longer clip only costs time; the first 12 s say it all


def _mel(freq):
    return 1127.0 * np.log(1.0 + freq / 700.0)


def _mel_banks() -> np.ndarray:
    """Kaldi's triangular mel filters, shape (80, 257)."""
    num_bins = _FFT_SIZE // 2
    bin_width = SAMPLE_RATE / _FFT_SIZE
    mel_low, mel_high = _mel(20.0), _mel(SAMPLE_RATE / 2)
    delta = (mel_high - mel_low) / (_NUM_MEL + 1)
    mels = _mel(bin_width * np.arange(num_bins))
    banks = np.zeros((_NUM_MEL, num_bins + 1), dtype=np.float32)
    for i in range(_NUM_MEL):
        left = mel_low + i * delta
        center = left + delta
        right = center + delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        banks[i, :num_bins] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANKS = _mel_banks()
_WINDOW = np.hamming(_FRAME_LEN).astype(np.float32)
_EPSILON = np.float32(1.1920929e-07)


def fbank(audio: np.ndarray) -> np.ndarray:
    """(frames, 80) log-mel features for 16 kHz mono float audio in [-1, 1]."""
    x = np.asarray(audio, dtype=np.float32) * 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(x, _FRAME_LEN)[::_FRAME_SHIFT].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    emphasised = np.empty_like(frames)
    emphasised[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    emphasised[:, 0] = frames[:, 0] * (1.0 - 0.97)
    emphasised *= _WINDOW
    power = np.abs(np.fft.rfft(emphasised, n=_FFT_SIZE, axis=1)) ** 2
    feats = np.log(np.maximum(power.astype(np.float32) @ _BANKS.T, _EPSILON))
    return feats - feats.mean(axis=0, keepdims=True)


class SpeakerModel:
    def __init__(self, path: str):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2  # beside Whisper and Kokoro; a clip is ~0.5 s regardless
        self._session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def embed(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Unit-length voiceprint, or None if the clip is too short to use."""
        audio = np.asarray(audio, dtype=np.float32)[: SAMPLE_RATE * _MAX_SECONDS]
        if len(audio) < _MIN_SAMPLES:
            return None
        feats = fbank(audio)[None].astype(np.float32)
        emb = self._session.run(None, {self._input: feats})[0][0].astype(np.float64)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class VoiceprintStore:
    """name -> samples (each one clip's voiceprint). A person is matched by the
    average of their samples."""

    # Camera-learned samples are capped so a long stretch of use can't bury the
    # ones from deliberately teaching Noah ("learn my voice").
    MAX_CAMERA_SAMPLES = 40

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._people: dict[str, list[dict]] = {}
        self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._people = {name: list(samples) for name, samples in data.get("people", {}).items()}
        except FileNotFoundError:
            self._people = {}
        except Exception as e:
            print(f"[speech] Couldn't read {self.path} ({e}) — starting with no voiceprints.")
            self._people = {}

    def _save(self):
        directory = os.path.dirname(self.path) or "."
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"people": self._people}, f)
            os.replace(tmp, self.path)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    def canonical(self, name: str) -> str:
        """The name as already stored (any case), else as given."""
        for existing in self._people:
            if existing.lower() == name.lower():
                return existing
        return name

    def _centroid(self, samples: list[dict]) -> np.ndarray:
        mean = np.mean([np.asarray(s["emb"], dtype=np.float64) for s in samples], axis=0)
        return mean / np.linalg.norm(mean)

    def identify(self, emb: np.ndarray) -> tuple[Optional[str], float, Optional[str], float]:
        """(best name, its score, runner-up name, its score); (None, 0, None, 0) when empty."""
        with self._lock:
            scores = sorted(
                ((cosine(emb, self._centroid(samples)), name) for name, samples in self._people.items() if samples),
                reverse=True,
            )
        if not scores:
            return None, 0.0, None, 0.0
        best = scores[0]
        second = scores[1] if len(scores) > 1 else (0.0, None)
        return best[1], best[0], second[1], second[0]

    def score_against(self, name: str, emb: np.ndarray) -> Optional[float]:
        with self._lock:
            samples = self._people.get(self.canonical(name))
            return cosine(emb, self._centroid(samples)) if samples else None

    def add(self, name: str, emb: np.ndarray, source: str, seconds: float) -> int:
        with self._lock:
            name = self.canonical(name)
            samples = self._people.setdefault(name, [])
            samples.append({"emb": [round(float(v), 6) for v in emb], "at": time.time(), "src": source, "secs": round(seconds, 1)})
            camera = [s for s in samples if s.get("src") == "camera"]
            for old in camera[: max(0, len(camera) - self.MAX_CAMERA_SAMPLES)]:
                samples.remove(old)
            self._save()
            return len(samples)

    def last_added(self, name: str, source: str) -> float:
        with self._lock:
            samples = self._people.get(self.canonical(name), [])
            return max((s["at"] for s in samples if s.get("src") == source), default=0.0)

    def forget(self, name: str) -> bool:
        with self._lock:
            name = self.canonical(name)
            if name not in self._people:
                return False
            del self._people[name]
            self._save()
            return True

    def people(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "name": name,
                    "samples": len(samples),
                    "seconds": round(sum(s.get("secs", 0) for s in samples), 1),
                    "taught": sum(1 for s in samples if s.get("src") == "enrol"),
                    "learned": sum(1 for s in samples if s.get("src") == "camera"),
                }
                for name, samples in sorted(self._people.items())
            ]
