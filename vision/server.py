import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from insightface.app import FaceAnalysis
from pydantic import BaseModel

load_dotenv()

# CPU-only end to end (onnxruntime's CPUExecutionProvider) — deliberately,
# so this never contends with Ollama/image-generation for VRAM, and so this
# whole feature ships on the 8GB edition too, unlike the SDXL/Hunyuan3D-2
# work which genuinely needs a GPU. Confirmed live before committing to
# this library: deepface is completely broken on this machine's Python
# version (every published release has unresolvable dependency conflicts),
# and the classic face_recognition library needs a model package that
# isn't on PyPI at all. insightface + onnxruntime installed cleanly and
# produced a correct detection + embedding on the first real test.
FACE_MODEL_NAME = os.environ.get("VISION_FACE_MODEL", "buffalo_l")
CAMERA_INDEX = int(os.environ.get("VISION_CAMERA_INDEX", "0"))
SCAN_INTERVAL_SECONDS = float(os.environ.get("VISION_SCAN_INTERVAL_SECONDS", "2"))
# ArcFace/buffalo_l's typical practical operating point for cosine
# similarity on webcam-quality images — not a universal constant, hence an
# env var override rather than a hardcoded assumption.
MATCH_THRESHOLD = float(os.environ.get("VISION_MATCH_THRESHOLD", "0.4"))
# A single scan tick is a coin flip against a bad angle/lighting moment —
# confirmed live: the same enrolled person flickered between their name and
# "unknown" across consecutive ticks. Rather than trusting one frame,
# identity is now decided from the last N ticks: a match in even one of
# them counts, so a brief bad frame doesn't erase an otherwise-solid read.
RECOGNITION_WINDOW = int(os.environ.get("VISION_RECOGNITION_WINDOW", "5"))
# Long enough that stepping out of frame briefly (e.g. to grab coffee)
# doesn't retrigger a greeting; short enough that a genuinely new visit
# later the same day does.
REANNOUNCE_COOLDOWN_SECONDS = float(os.environ.get("VISION_REANNOUNCE_COOLDOWN_SECONDS", "300"))
# Someone walking into frame is usually caught moving or side-on for the
# first frame or two, which reads as "unknown" before the next frame
# recognises them — that announced a stranger, then "welcome back", on
# nearly every arrival. A stranger is now only announced once "unknown" has
# held this long (a few scan ticks) without turning into a known name.
UNKNOWN_CONFIRM_SECONDS = float(os.environ.get("VISION_UNKNOWN_CONFIRM_SECONDS", "8"))

FACES_FILE = os.path.join(os.path.dirname(__file__), "faces.json")

# --- Enrolment quality ---
# Photo enrolment used to store whatever face it found, however blurry,
# tiny or side-on — and a bad sample is a standing source of wrong matches.
MIN_DET_SCORE = float(os.environ.get("VISION_ENROLL_MIN_DET_SCORE", "0.6"))
MIN_FACE_PX = int(os.environ.get("VISION_ENROLL_MIN_FACE_PX", "60"))       # face height, pixels
MAX_YAW_DEG = float(os.environ.get("VISION_ENROLL_MAX_YAW", "45"))
# Variance of the Laplacian over the face crop (resized to 128px): low =
# blurry. Deliberately lenient until tuned on real cameras — every value
# is logged so it can be.
MIN_SHARPNESS = float(os.environ.get("VISION_ENROLL_MIN_SHARPNESS", "20"))
# Above this, a new photo of the same person adds nothing (it's the same picture).
DUPLICATE_SIMILARITY = 0.98

# --- Live (camera) enrolment ---
# The page shows the camera with a head-shaped outline to fit your face
# into; samples are only taken while the face sits inside it, which pins
# every sample to the same position and distance (~40-60cm on a typical
# webcam). The outline is defined relative to the frame height, and the
# page draws it from these same numbers (sent in /enroll/live/status).
GUIDE_CX = 0.5           # outline centre, fraction of frame width
GUIDE_CY = 0.47          # outline centre, fraction of frame height
GUIDE_RY = 0.27          # outline half-height, fraction of frame height
GUIDE_ASPECT = 0.76      # outline width / height (roughly a head)
# Detected face box height as a fraction of the outline's height — the box
# runs brow to chin, so a head that fills the outline gives ~0.6.
FACE_FIT_MIN = 0.50      # smaller = too far away
FACE_FIT_MAX = 0.78      # bigger = too close
FACE_FIT_CENTRE_X = 0.30  # allowed offset, fraction of the outline's half-width
FACE_FIT_CENTRE_Y = 0.25  # allowed offset, fraction of the outline's half-height
STRAIGHT_MAX_YAW = 10.0
SIDE_MIN_YAW = 12.0
SIDE_MAX_YAW = 35.0
SAMPLE_GAP_SECONDS = 0.6
ENROLL_SESSION_TIMEOUT_SECONDS = 120
ENROLL_STEPS = [
    {"key": "straight", "instruction": "Look straight at the camera and hold still.", "count": 4},
    {"key": "side1", "instruction": "Now turn your head slightly to one side.", "count": 2},
    {"key": "side2", "instruction": "Now turn slightly to the other side.", "count": 2},
]

# Recently seen unknown faces, so "that's Sarah" right after Noah says he
# doesn't recognise someone can enrol her from what the camera just saw.
RECENT_UNKNOWN_SECONDS = 120
_recent_unknown = deque(maxlen=30)  # (unix time, embedding)

# Held by whoever is using the camera: the background scan for one quick
# frame per tick, or a live enrolment for its whole session.
_camera_lock = threading.Lock()
_faces_lock = threading.Lock()

app = FastAPI(title="N.O.A.H. Vision Service")

print(f"[vision] Loading face model '{FACE_MODEL_NAME}' (CPU)...")
face_app = FaceAnalysis(name=FACE_MODEL_NAME, providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("[vision] Face model loaded.")


def load_known_faces():
    try:
        with open(FACES_FILE, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_known_faces(faces):
    # write beside it and swap, so a crash mid-save can't lose the enrolled faces
    tmp = FACES_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(faces, f)
    os.replace(tmp, FACES_FILE)


known_faces = load_known_faces()
print(f"[vision] Loaded {len(known_faces)} enrolled face(s).")


def cosine_similarity(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def best_match(embedding):
    best_name = None
    best_score = 0.0
    for entry in known_faces:
        score = cosine_similarity(embedding, entry["embedding"])
        if score > best_score:
            best_score = score
            best_name = entry["name"]
    if best_name is not None and best_score >= MATCH_THRESHOLD:
        return best_name
    return None


def face_area(face):
    return (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])


def face_yaw(face):
    # buffalo_l's 3D landmark model gives pose as [pitch, yaw, roll] degrees.
    pose = getattr(face, "pose", None)
    return float(pose[1]) if pose is not None else None


def face_pitch(face):
    pose = getattr(face, "pose", None)
    return float(pose[0]) if pose is not None else None


def face_sharpness(frame, face):
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    h, w = frame.shape[:2]
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def photo_quality_problem(frame, face):
    """Why this face makes a poor enrolment sample, or None if it's fine."""
    height = face.bbox[3] - face.bbox[1]
    yaw = face_yaw(face)
    sharpness = face_sharpness(frame, face)
    print(f"[vision] enrol photo: det {face.det_score:.2f}, height {height:.0f}px, yaw {yaw}, sharpness {sharpness:.0f}")
    if face.det_score < MIN_DET_SCORE:
        return "The face in that photo isn't clear enough — try a clearer, front-facing photo."
    if height < MIN_FACE_PX:
        return "The face in that photo is too small — try one where the face is bigger in the picture."
    if yaw is not None and abs(yaw) > MAX_YAW_DEG:
        return "The face in that photo is turned too far away — try one facing the camera."
    if sharpness < MIN_SHARPNESS:
        return "That photo is too blurry to learn a face from — try a sharper one."
    return None


def find_conflict(embeddings, name):
    """Another enrolled person these samples look like, if most of them match
    someone else: {"name", "score"} or None."""
    votes = {}
    for emb in embeddings:
        best_name, best_score = None, 0.0
        for entry in known_faces:
            if entry["name"].lower() == name.lower():
                continue
            score = cosine_similarity(emb, entry["embedding"])
            if score > best_score:
                best_name, best_score = entry["name"], score
        if best_name is not None and best_score >= MATCH_THRESHOLD:
            prev = votes.get(best_name, (0, 0.0))
            votes[best_name] = (prev[0] + 1, max(prev[1], best_score))
    if not votes:
        return None
    other, (count, score) = max(votes.items(), key=lambda kv: kv[1][0])
    if count * 2 >= len(embeddings):
        return {"name": other, "score": round(score, 2)}
    return None


def samples_for(name):
    return sum(1 for e in known_faces if e["name"].lower() == name.lower())


def canonical_name(name):
    """An existing person's name as first enrolled ("joshua" -> "Joshua")."""
    for e in known_faces:
        if e["name"].lower() == name.lower():
            return e["name"]
    return name


def add_samples(name, embeddings, source):
    now = datetime.now(timezone.utc).isoformat()
    with _faces_lock:
        for emb in embeddings:
            known_faces.append({"name": name, "embedding": [float(v) for v in emb], "source": source, "addedAt": now})
        save_known_faces(known_faces)
    # Don't "Welcome back" someone who was just introduced.
    with _state_lock:
        _last_announced[name] = time.time()


# Shared between the background thread and the /pending-event handler —
# small, contained lock rather than a heavier queue library, matching this
# codebase's preference for small direct pieces.
_state_lock = threading.Lock()
_pending_events = []
_current_identity = None  # None | "unknown" | a known name
_last_announced = {}  # name-or-"unknown" -> unix timestamp
_unknown_since = None  # start of the current "unknown" stretch, until it's announced
# Raw per-tick reads (only appended when the camera actually produced a
# frame) — _current_identity is derived from this window, not from any
# single tick. See compute_effective_identity below.
_recent_identities = deque(maxlen=RECOGNITION_WINDOW)
# Tracks whether the last scan tick could actually open the camera, separate
# from _current_identity being None (which also means "nobody's there") —
# without this, a camera the OS won't hand over (confirmed directly: the
# Windows Camera app holds it exclusively and blocks DirectShow entirely)
# looks identical to a genuinely empty room to anything reading /status.
_camera_reachable = True
# What the most recent frame itself showed (not the smoothed identity above):
# when it was read, how many faces were in it, and who the largest was. Lets
# Noah tell that exactly one known person is in view right now.
_last_tick = None


def capture_one_frame():
    # Opened and released per tick, not held open continuously — keeps the
    # camera's hardware "in use" indicator light only flickering briefly
    # per scan instead of staying lit the whole time this service runs, a
    # real (if partial) privacy mitigation for a feature that's already
    # off by default.
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def compute_effective_identity(window):
    # Most recent named match wins over anything else in the window — a
    # solid recognition a couple of ticks ago should survive one bad-angle
    # "unknown" frame in between, not get erased by it.
    for identity in reversed(window):
        if identity is not None and identity != "unknown":
            return identity
    if "unknown" in window:
        return "unknown"
    return None


def note_identity(identity, latest_raw, now):
    """Records this tick's verdict and queues any greeting. Call with _state_lock held.
    latest_raw is this tick's own read, so a stranger who has already walked
    off (but still lingers in the window) isn't announced after they've gone."""
    global _current_identity, _unknown_since
    if identity != _current_identity:
        _current_identity = identity
        _unknown_since = now if identity == "unknown" else None
        if identity is not None and identity != "unknown":
            if now - _last_announced.get(identity, 0) >= REANNOUNCE_COOLDOWN_SECONDS:
                _last_announced[identity] = now
                _pending_events.append({"type": "known", "name": identity})
    # Strangers wait for UNKNOWN_CONFIRM_SECONDS first (see its comment).
    if (identity == "unknown" and latest_raw == "unknown" and _unknown_since is not None
            and now - _unknown_since >= UNKNOWN_CONFIRM_SECONDS):
        _unknown_since = None
        if now - _last_announced.get("unknown", 0) >= REANNOUNCE_COOLDOWN_SECONDS:
            _last_announced["unknown"] = now
            _pending_events.append({"type": "unknown", "name": None})


def scan_loop():
    global _camera_reachable, _last_tick
    while True:
        # A live enrolment holds the camera for its whole session — skip
        # scanning until it's done rather than fight it for the device.
        if not _camera_lock.acquire(blocking=False):
            time.sleep(0.5)
            continue
        try:
            try:
                frame = capture_one_frame()
            finally:
                _camera_lock.release()
            raw_identity = None
            face_count = 0
            if frame is not None:
                faces = face_app.get(frame)
                face_count = len(faces)
                if faces:
                    # Multiple simultaneous people is real scope creep this
                    # feature doesn't need — just take the largest face.
                    largest = max(faces, key=face_area)
                    matched_name = best_match(largest.embedding)
                    raw_identity = matched_name if matched_name else "unknown"
                    # Kept briefly so "that's Sarah" can enrol her — only
                    # clear, reasonably sized faces make useful samples.
                    if not matched_name and largest.det_score >= 0.7 and (largest.bbox[3] - largest.bbox[1]) >= 70:
                        with _state_lock:
                            _recent_unknown.append((time.time(), largest.embedding.copy()))

            with _state_lock:
                _camera_reachable = frame is not None
                if frame is not None:
                    _last_tick = {"at": time.time(), "faces": face_count, "identity": raw_identity}
                # A failed capture isn't evidence of anything — skip it
                # rather than let it count as a "nobody's there" vote.
                if frame is not None:
                    _recent_identities.append(raw_identity)
                note_identity(compute_effective_identity(_recent_identities), raw_identity, time.time())
        except Exception as e:
            print(f"[vision] Scan loop error (non-fatal, retrying next tick): {e}")

        time.sleep(SCAN_INTERVAL_SECONDS)


threading.Thread(target=scan_loop, daemon=True).start()


class EnrollRequest(BaseModel):
    name: str
    base64: str
    mimeType: str = ""
    # Save even though the face looks like someone already enrolled (the
    # user said "yes" after being warned).
    force: bool = False


@app.get("/health")
async def health():
    return {"status": "ok", "known_face_count": len(known_faces)}


@app.get("/pending-event")
async def pending_event():
    with _state_lock:
        if _pending_events:
            return _pending_events.pop(0)
    return None


@app.get("/status")
async def status():
    # Unlike /pending-event (pop-once, for the proactive-greeting poll), this
    # is read-only — for a direct "who's there right now" style question,
    # which shouldn't consume/clear the event queue as a side effect.
    with _state_lock:
        tick = None
        if _last_tick is not None:
            tick = {**_last_tick, "age": round(time.time() - _last_tick["at"], 1)}
        return {"identity": _current_identity, "camera_ok": _camera_reachable, "tick": tick}


# A camera opened cold hands back dark, badly exposed frames until its auto
# exposure settles; the scan loop doesn't care, but a picture someone looks
# at does. These first frames are read and thrown away.
SNAPSHOT_WARMUP_FRAMES = int(os.environ.get("VISION_SNAPSHOT_WARMUP_FRAMES", "10"))


# One picture from the camera, only when asked ("take a picture", "what am I
# holding?"). Nothing is kept here — the JPEG goes straight back to Noah.
# Plain def, not async: FastAPI runs it in a worker thread, so the camera
# wait doesn't hold up the other endpoints.
@app.get("/snapshot")
def snapshot():
    # The scan loop only holds the camera for a moment; a live face scan holds
    # it for its whole session, which is the one case this gives up on.
    if not _camera_lock.acquire(timeout=5):
        raise HTTPException(status_code=409, detail="The camera is busy with a face scan.")
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                raise HTTPException(status_code=503, detail="The camera can't be opened (another app may be using it).")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            frame = None
            for _ in range(max(1, SNAPSHOT_WARMUP_FRAMES)):
                ok, f = cap.read()
                if ok:
                    frame = f
            if frame is None:
                raise HTTPException(status_code=503, detail="The camera didn't return a picture.")
        finally:
            cap.release()
    finally:
        _camera_lock.release()
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Couldn't encode the picture.")
    print(f"[vision] Snapshot taken on request ({frame.shape[1]}x{frame.shape[0]})", flush=True)
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


@app.post("/enroll")
async def enroll(req: EnrollRequest):
    import base64 as b64

    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")

    try:
        image_bytes = b64.b64decode(req.base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from e

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode the attached image.")

    faces = face_app.get(frame)
    if not faces:
        # SCRFD (the buffalo_l detector) is tuned for typical webcam framing,
        # where a face occupies a modest fraction of the frame — confirmed
        # directly that it misses faces in a tight close-up crop (e.g. a
        # face filling most of a 1024x1024 photo), and that what fixes it is
        # shrinking the face-to-frame *ratio*, not the image's absolute
        # resolution (a uniform resize alone doesn't touch that ratio and
        # doesn't help). Padding the frame onto a larger blank canvas shrinks
        # the ratio without touching the face's actual pixel detail. Chat-
        # driven enrollment gets arbitrary user photos, not just webcam-
        # distance shots, so retry once padded before giving up.
        h, w = frame.shape[:2]
        padded = np.full((h * 2, w * 2, 3), 128, dtype=np.uint8)
        padded[h // 2:h // 2 + h, w // 2:w // 2 + w] = frame
        faces = face_app.get(padded)
        frame = padded

    if not faces:
        raise HTTPException(
            status_code=400,
            detail="No face detected in the attached image — try a clearer, front-facing photo."
        )

    largest = max(faces, key=face_area)
    problem = photo_quality_problem(frame, largest)
    if problem:
        raise HTTPException(status_code=422, detail=problem)

    name = canonical_name(name)
    same_person = [e["embedding"] for e in known_faces if e["name"] == name]
    if any(cosine_similarity(largest.embedding, e) >= DUPLICATE_SIMILARITY for e in same_person):
        return {"success": True, "name": name, "duplicate": True, "samples": len(same_person)}

    if not req.force:
        conflict = find_conflict([largest.embedding], name)
        if conflict:
            # 409 with the lookalike, so the caller can ask "save anyway?"
            raise HTTPException(status_code=409, detail={
                "message": f"That face looks a lot like {conflict['name']}.",
                "conflict": conflict,
            })

    add_samples(name, [largest.embedding], "photo")
    return {"success": True, "name": name, "samples": samples_for(name)}


# --- Managing who's enrolled ---

@app.get("/faces")
async def list_faces():
    counts = {}
    for e in known_faces:
        counts[e["name"]] = counts.get(e["name"], 0) + 1
    return {"faces": [{"name": n, "samples": c} for n, c in sorted(counts.items(), key=lambda kv: kv[0].lower())]}


@app.delete("/faces/{name}")
async def forget_face(name: str):
    with _faces_lock:
        before = len(known_faces)
        known_faces[:] = [e for e in known_faces if e["name"].lower() != name.lower()]
        removed = before - len(known_faces)
        if removed:
            save_known_faces(known_faces)
    if not removed:
        raise HTTPException(status_code=404, detail=f"No saved face for {name}.")
    with _state_lock:
        _recent_identities.clear()
    return {"success": True, "name": name, "removed": removed}


# --- Naming someone the camera just saw ("that's Sarah") ---

def _recent_unknown_embeddings():
    cutoff = time.time() - RECENT_UNKNOWN_SECONDS
    with _state_lock:
        return [(t, e) for t, e in _recent_unknown if t >= cutoff]


@app.get("/recent-unknown")
async def recent_unknown():
    recent = _recent_unknown_embeddings()
    return {
        "count": len(recent),
        "lastSeenSecondsAgo": round(time.time() - recent[-1][0], 1) if recent else None,
    }


class NameRecentRequest(BaseModel):
    name: str
    force: bool = False


@app.post("/enroll/recent")
async def enroll_recent(req: NameRecentRequest):
    name = canonical_name(req.name.strip())
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    recent = _recent_unknown_embeddings()
    if not recent:
        raise HTTPException(status_code=404, detail="I haven't seen an unfamiliar face in the last couple of minutes.")
    # Up to 5 samples, newest first, skipping near-identical frames.
    picked = []
    for _, emb in reversed(recent):
        if all(cosine_similarity(emb, p) < 0.95 for p in picked):
            picked.append(emb)
        if len(picked) >= 5:
            break
    if not req.force:
        conflict = find_conflict(picked, name)
        if conflict:
            raise HTTPException(status_code=409, detail={
                "message": f"That face looks a lot like {conflict['name']}.",
                "conflict": conflict,
            })
    add_samples(name, picked, "named")
    with _state_lock:
        _recent_unknown.clear()
        _recent_identities.clear()
    return {"success": True, "name": name, "saved": len(picked), "samples": samples_for(name)}


# --- Live enrolment with the face outline ---

class LiveEnrollment:
    """One camera enrolment session: holds the camera, streams a preview,
    and keeps frames where the face fits the outline, is still and sharp,
    and is at the angle the current step asks for."""

    def __init__(self, name):
        self.id = uuid.uuid4().hex[:8]
        self.name = name
        self.phase = "starting"   # starting | capturing | confirm | done | cancelled | error
        self.step = 0
        self.step_taken = 0
        self.samples = []         # embeddings kept so far
        self.side1_sign = None    # which way the first side turn went
        self.instruction = ENROLL_STEPS[0]["instruction"]
        self.feedback = "Starting the camera..."
        self.fit = False
        self.message = ""
        self.conflict = None
        self.aspect = 4 / 3
        self.latest_jpeg = None
        self.started = time.time()
        self.ended_at = None
        self.last_sample_at = 0.0
        self.last_centre = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._frame = None
        self._frame_lock = threading.Lock()

    @property
    def needed(self):
        return sum(s["count"] for s in ENROLL_STEPS)

    def status(self):
        with self.lock:
            rx = GUIDE_RY * GUIDE_ASPECT / self.aspect  # half-width as a fraction of frame width
            return {
                "active": self.phase in ("starting", "capturing", "confirm"),
                "id": self.id,
                "name": self.name,
                "phase": self.phase,
                "step": self.step,
                "stepCount": len(ENROLL_STEPS),
                "instruction": self.instruction,
                "feedback": self.feedback,
                "fit": self.fit,
                "taken": len(self.samples),
                "needed": self.needed,
                "aspect": self.aspect,
                "guide": {"cx": GUIDE_CX, "cy": GUIDE_CY, "rx": rx, "ry": GUIDE_RY},
                "conflict": self.conflict,
                "message": self.message,
                "samples": samples_for(self.name),
                "endedSecondsAgo": round(time.time() - self.ended_at, 1) if self.ended_at else None,
            }

    def start(self):
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._analyse_loop, daemon=True).start()

    def finish(self, phase, message):
        with self.lock:
            self.phase = phase
            self.message = message
            self.ended_at = time.time()
            self.fit = False
        self.stop_event.set()

    def _capture_loop(self):
        if not _camera_lock.acquire(timeout=10):
            self.finish("error", "The camera is busy — try again in a moment.")
            return
        cap = None
        try:
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                self.finish("error", "I couldn't open the camera. Is another app (like the Windows Camera app) using it?")
                return
            with self.lock:
                self.phase = "capturing"
                self.feedback = "Fit your face inside the outline."
            last_jpeg_at = 0.0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    continue
                h, w = frame.shape[:2]
                with self._frame_lock:
                    self._frame = frame
                now = time.time()
                if now - last_jpeg_at >= 1 / 15:
                    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    if ok:
                        with self.lock:
                            self.latest_jpeg = jpg.tobytes()
                            self.aspect = w / h
                    last_jpeg_at = now
        finally:
            if cap is not None:
                cap.release()
            _camera_lock.release()

    def _analyse_loop(self):
        while not self.stop_event.is_set():
            if time.time() - self.started > ENROLL_SESSION_TIMEOUT_SECONDS:
                self.finish("error", "That took too long, so I stopped the camera. Say \"scan my face\" to try again.")
                return
            with self._frame_lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                self._analyse(frame)
            except Exception as e:
                print(f"[vision] live enrolment frame error (skipped): {e}")

    def _say(self, feedback, fit=False):
        with self.lock:
            self.feedback = feedback
            self.fit = fit

    def _analyse(self, frame):
        if self.step >= len(ENROLL_STEPS) or self.stop_event.is_set():
            return
        h, w = frame.shape[:2]
        faces = face_app.get(frame)
        if not faces:
            self.last_centre = None
            return self._say("I can't see your face — fit it inside the outline.")
        faces.sort(key=face_area, reverse=True)
        face = faces[0]
        if len(faces) > 1 and face_area(faces[1]) > 0.5 * face_area(face):
            return self._say("Just one person in view, please.")

        # Where the face sits relative to the outline.
        ry = GUIDE_RY * h
        rx = ry * GUIDE_ASPECT
        cx, cy = GUIDE_CX * w, GUIDE_CY * h
        x1, y1, x2, y2 = face.bbox
        fw, fh = x2 - x1, y2 - y1
        fcx, fcy = (x1 + x2) / 2, (y1 + y2) / 2
        size = fh / (2 * ry)
        # The box's centre (around the nose) sits a little below the head's.
        dx = (fcx - cx) / rx
        dy = (fcy - (cy + 0.08 * 2 * ry)) / ry
        if size < FACE_FIT_MIN:
            return self._say("Move a little closer.")
        if size > FACE_FIT_MAX:
            return self._say("Move back a little.")
        # The camera sees you mirrored: your face on the left of its image
        # means you're off to your right, so you need to move to your left.
        if dx < -FACE_FIT_CENTRE_X:
            return self._say("Move a little to your left.")
        if dx > FACE_FIT_CENTRE_X:
            return self._say("Move a little to your right.")
        if dy < -FACE_FIT_CENTRE_Y:
            return self._say("Lower your face a little.")
        if dy > FACE_FIT_CENTRE_Y:
            return self._say("Raise your face a little.")

        # Inside the outline — now still, clear, and at the right angle?
        centre = (fcx, fcy)
        moved = self.last_centre is None or np.hypot(centre[0] - self.last_centre[0], centre[1] - self.last_centre[1]) > 0.05 * fw
        self.last_centre = centre
        if moved:
            return self._say("Hold still...", fit=True)
        if face.det_score < 0.7:
            return self._say("I can't see your face clearly — check the lighting.", fit=True)
        sharpness = face_sharpness(frame, face)
        if sharpness < MIN_SHARPNESS:
            return self._say("Hold still — the picture's a bit blurry.", fit=True)

        step = ENROLL_STEPS[self.step]
        yaw = face_yaw(face)
        if yaw is not None:
            if step["key"] == "straight":
                pitch = face_pitch(face)
                if abs(yaw) > STRAIGHT_MAX_YAW or (pitch is not None and abs(pitch) > 20):
                    return self._say("Look straight at the camera.", fit=True)
            else:
                if abs(yaw) < SIDE_MIN_YAW:
                    return self._say("Turn your head a little more.", fit=True)
                if abs(yaw) > SIDE_MAX_YAW:
                    return self._say("Not quite so far.", fit=True)
                sign = 1 if yaw > 0 else -1
                if step["key"] == "side2" and self.side1_sign is not None and sign == self.side1_sign:
                    return self._say("Now the other way.", fit=True)

        now = time.time()
        if now - self.last_sample_at < SAMPLE_GAP_SECONDS:
            return self._say("Good — hold it there.", fit=True)
        emb = face.embedding
        if any(cosine_similarity(emb, s) >= DUPLICATE_SIMILARITY for s in self.samples):
            return self._say("Good — hold it there.", fit=True)

        print(f"[vision] live enrolment {self.name}: sample {len(self.samples) + 1}/{self.needed} "
              f"(step {step['key']}, size {size:.2f}, yaw {yaw}, det {face.det_score:.2f}, sharpness {sharpness:.0f})")
        with self.lock:
            self.samples.append(emb.copy())
            self.last_sample_at = now
            self.step_taken += 1
            if step["key"] == "side1" and yaw is not None:
                self.side1_sign = 1 if yaw > 0 else -1
            if self.step_taken >= step["count"]:
                self.step += 1
                self.step_taken = 0
                if self.step < len(ENROLL_STEPS):
                    self.instruction = ENROLL_STEPS[self.step]["instruction"]
            self.feedback = "Got it."
            self.fit = True
            all_done = self.step >= len(ENROLL_STEPS)
        if all_done:
            self._complete()

    def _complete(self):
        self.stop_event.set()  # done with the camera
        conflict = find_conflict(self.samples, self.name)
        if conflict:
            with self.lock:
                self.phase = "confirm"
                self.conflict = conflict
                self.fit = False
                # Usually the scan was started under the wrong name (someone
                # else said "scan my face"), so offer the lookalike first.
                self.instruction = f"This looks like {conflict['name']}, not {self.name}."
                self.feedback = f"Save it as {conflict['name']}?"
            return
        self.save()

    def save(self, name=None):
        if name:
            with self.lock:
                self.name = canonical_name(name.strip())
        add_samples(self.name, self.samples, "live")
        self.finish("done", f"Saved {len(self.samples)} samples of {self.name}'s face — {samples_for(self.name)} in total.")


_live = None  # the current/most recent LiveEnrollment


class LiveStartRequest(BaseModel):
    name: str


@app.post("/enroll/live/start")
async def live_start(req: LiveStartRequest):
    global _live
    name = canonical_name(req.name.strip())
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    if _live is not None and _live.status()["active"]:
        raise HTTPException(status_code=409, detail="A face scan is already running.")
    _live = LiveEnrollment(name)
    _live.start()
    return _live.status()


@app.get("/enroll/live/status")
async def live_status():
    if _live is None:
        return {"active": False, "phase": "none"}
    return _live.status()


@app.get("/enroll/live/stream")
async def live_stream():
    session = _live
    if session is None:
        raise HTTPException(status_code=404, detail="No face scan running.")

    async def frames():
        last = None
        while session.phase in ("starting", "capturing"):
            jpg = session.latest_jpeg
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.05)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


class LiveConfirmRequest(BaseModel):
    save: bool
    # Save under this name instead of the one the scan started with
    # (e.g. the lookalike it turned out to be).
    name: str | None = None


@app.post("/enroll/live/confirm")
async def live_confirm(req: LiveConfirmRequest):
    if _live is None or _live.phase != "confirm":
        raise HTTPException(status_code=409, detail="Nothing waiting to be confirmed.")
    if req.save:
        _live.save(req.name)
    else:
        _live.finish("cancelled", "Okay — I didn't save it.")
    return _live.status()


@app.post("/enroll/live/cancel")
async def live_cancel():
    if _live is not None and _live.status()["active"]:
        _live.finish("cancelled", "Face scan cancelled — nothing was saved.")
    return live_status_sync()


def live_status_sync():
    return _live.status() if _live is not None else {"active": False, "phase": "none"}
