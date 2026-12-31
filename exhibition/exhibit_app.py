"""
FacePipeline - exhibition version (CCI Winter Festival).

A simplified, full-screen kiosk built on the main tool. It does not change the main tool: it only imports it.

Two faces side by side:
  left   "Your face"                 - the camera, tracked by MediaPipe (shown only; it copies the visitor).
  right  "The face from your voice"  - the trained models: the emotion model (1st) and the face model (2nd).

Two modes, and a label that always says whether the camera feeds the right-hand face:
  Listening (normal)  - voice only, no camera in the prediction: the voice -> the emotion model -> the face model.
                        It always listens. Visitors can drag the dot on the feelings map to try a feeling: it
                        steers the face but nothing learns, and the dot drifts back to the voice's own feeling.
  Teaching            - "Start teaching" (up to max_record_seconds). Like the main app's enrollment:
                        the emotion is a mix of the visitor's facial expression (HSEmotion) and the voice
                        emotion model - or the orange dot, if they drag it on the feelings map. The face model
                        (2nd model) learns live: this moment of voice + this emotion -> the visitor's real face
                        (MediaPipe), and the emotion model (1st) learns: this moment of voice -> that feeling.
Back in Listening, the right-hand face is driven by the voice only again, with what both models learned.

How teaching works: nothing is pre-trained - the face starts blank (neutral face, neutral feeling) and is built
live from teaching. Lessons are a memory ("voice like this -> this feeling", "voice + feeling like this -> this
face"); a new moment that sounds like a taught one is pulled towards what was taught. Instant: no retraining
wait. (The model file in model_path is only used for how the voice is measured, not for its trained behaviour.) Lessons are kept across the
festival ("Taught in N takes"; emotion_lessons.npz and face_lessons.npz).

While teaching, the visitor's face and voice are recorded for the research (an on-screen notice says so).

Keys (for you, not visitors):
  Space             Start teaching / Stop
  Esc               leave / enter full screen
  Ctrl+Shift+R      same as the Clear learning button (asks first)
  Ctrl+H            open / close the staff menu (also: tap the faint gear in the top-right corner 3 times quickly)
                    The staff menu has the sliders (Lip-sync, Boost brows, Boost all), Reset view and Clear learning.
  Ctrl+Q            quit

Run:  OpenExhibition.cmd   (or: python exhibition/exhibit_app.py)
Settings: exhibition/exhibit_settings.json (made on first run; empty values fall back to the main settings.json)
Problems: everything is logged to exhibition/exhibit_log.txt (including hard crashes and freezes).
"""

import faulthandler
import functools
import json
import math
import os
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from facepipeline.config import HEAD_NAMES, SAMPLE_RATE, load_settings  # noqa: E402

SETTINGS_PATH = HERE / "exhibit_settings.json"
LOG_PATH = HERE / "exhibit_log.txt"

# Everything that goes wrong is written to exhibit_log.txt, including hard crashes (faulthandler).
try:
    _LOG = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    faulthandler.enable(_LOG)
except OSError:
    _LOG = None


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line)
    if _LOG:
        try:
            _LOG.write(line + "\n")
        except Exception:
            pass


def _excepthook(kind, value, tb):
    log("UNCAUGHT " + "".join(traceback.format_exception(kind, value, tb)))


sys.excepthook = _excepthook
if hasattr(threading, "excepthook"):
    threading.excepthook = lambda a: log("THREAD " + "".join(
        traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)))

DEFAULTS = {
    "model_path": "",            # empty = the model in the main settings.json
    "face_model_path": "",       # empty = the head in the main settings.json (used for both faces)
    "tracked_face_model_path": "",  # empty = the same head as the voice face (best for comparing)
    "audio_device": None,        # None = the default microphone; or a device number / name
    "camera_on": True,           # the camera (left face, and the facial expression while teaching)
    "camera_index": 0,           # which camera (0 = the first one)
    "max_record_seconds": 45,    # teaching stops by itself after this long
    "teach_face_share": 0.6,     # while teaching: share of the facial expression in the emotion (rest = voice)
    "face_size_px": 500,         # size of each 3D face on screen (bigger = slower)
    "face_fps": 15,              # most face redraws per second
    "record_with_consent": True, # record the visitor's face and voice while teaching (an on-screen notice says so)
    "recordings_dir": "",        # empty = exhibition/recordings
    "fullscreen": True,
    "boost": None,               # voice face: None = the main settings' Boost all
    "brow_boost": None,          # voice face: None = the main settings' Boost brows
    "lipsync": None,             # voice face: live lip-sync layer 0..1 (None = the panel's Rhubarb strength)
    "lipsync_gain": 15.0,        # how much the voice's loudness opens the mouth (raise for a quiet microphone)
    "menu_taps": 3,              # quick taps on the faint gear that open the staff menu (1 = a single click)
    "rest_after_seconds": 3,     # a face goes back to its resting face after this long with no input
                                 # (voice face: no sound above quiet_level; your face: nobody in front of the camera)
    "quiet_level": 0.008,        # sound below this counts as silence (raise it if the room is noisy)
    "script_path": "",           # the text to read aloud (empty = default prompt in prompts/)
    "script_speed": 16,          # how fast the text scrolls, pixels a second (also in the staff menu)
    "camera_preview_px": 280,    # width of the live camera picture, bottom left (0 = don't show it)
    "tracked_boost": 1.0,        # camera face: shown as tracked (raise if it looks too subtle)
    "tracked_brow_boost": 1.0,
    "show_head_movement": True,
    "emotion_boost": 3.0,        # how much the feeling (dot / emotion guess) counts in the face model, on top of
                                 # the trained model's own emotion weight (1 = as in the main app; bigger = moving
                                 # the dot changes the face more)
    "teach_reach": 0.35,         # how far a lesson reaches to other moments (bigger = lessons spread wider)
    "learner": "gp",             # "gp" = Gaussian process (fits one person's teaching closely);
                                 # "kernel" = the earlier soft kernel blending (fallback)
    "gp_noise": 0.1,             # GP: how noisy taught moments are taken to be (bigger = smoother, less exact copying)
    "live_lesson_weight": 0.4,   # kernel learner only: how strongly each taught quarter-second counts against neutral
    "max_lessons": 6000,         # lesson windows kept (oldest dropped first; the GP keeps at most 2000)
    "dot_drift_seconds": 15,     # the orange dot slowly drifts to the face's own reading over about this long
    "idle_reset_seconds": 40,    # back to the plain start after this long without anyone touching it
    "title": "Teach the face",
}

# the names around the feelings map - the same as the main panel's emotion plane (circumplex order, degrees
# anticlockwise from "pleased" just above the right end of the valence axis)
EMOTION_RING = (("pleased", 15), ("happy", 45), ("excited", 75), ("annoying", 105), ("angry", 135),
                ("nervous", 165), ("sad", 195), ("bored", 225), ("sleepy", 255), ("calm", 285),
                ("peaceful", 315), ("relaxed", 345))
EMOTION_NAMES = {"neutral": (0.0, 0.0)}
EMOTION_NAMES.update({n: (0.8 * math.cos(math.radians(d)), 0.8 * math.sin(math.radians(d))) for n, d in EMOTION_RING})

# four colour families, one per quarter of the map: yellow = happy/excited, red = angry/nervous, blue = sad/bored/
# sleepy, green = calm/relaxed. They blend only where the quarters meet, and fade to neutral towards the middle.
_YELLOW, _RED, _BLUE, _GREEN = "#f0a92a", "#d64541", "#4a78c9", "#3fa36b"
EMOTION_COLOURS = {"pleased": _YELLOW, "happy": _YELLOW, "excited": _YELLOW,
                   "annoying": _RED, "angry": _RED, "nervous": _RED,
                   "sad": _BLUE, "bored": _BLUE, "sleepy": _BLUE,
                   "calm": _GREEN, "peaceful": _GREEN, "relaxed": _GREEN}
_RING_DEG = np.array([d for _n, d in EMOTION_RING] + [EMOTION_RING[0][1] + 360], dtype=float)
_RING_RGB = np.array([[int(EMOTION_COLOURS[n][i:i + 2], 16) for i in (1, 3, 5)] for n, _d in EMOTION_RING]
                     + [[int(EMOTION_COLOURS[EMOTION_RING[0][0]][i:i + 2], 16) for i in (1, 3, 5)]], dtype=float)
NEUTRAL_RGB = np.array([184, 184, 192], dtype=float)


def _ring_rgb(v, a):
    """The blended name colour for (valence, arousal) arrays, and how far from the middle (0..1)."""
    v, a = np.asarray(v, dtype=float), np.asarray(a, dtype=float)
    ang = np.degrees(np.arctan2(a, v)) % 360
    ang = np.where(ang < _RING_DEG[0], ang + 360, ang)
    i = np.clip(np.searchsorted(_RING_DEG, ang), 1, len(_RING_DEG) - 1)
    t = ((ang - _RING_DEG[i - 1]) / (_RING_DEG[i] - _RING_DEG[i - 1]))[..., None]
    rgb = _RING_RGB[i - 1] * (1 - t) + _RING_RGB[i] * t
    r = np.clip(np.hypot(v, a) / 0.8, 0, 1)[..., None]
    return rgb, r


def emotion_colour(v, a):
    """The colour of a feeling: its name's colour, fading to grey towards the neutral middle (cached)."""
    return _emotion_colour(round(float(v), 2), round(float(a), 2))


@functools.lru_cache(maxsize=4096)
def _emotion_colour(v, a):
    rgb, r = _ring_rgb(v, a)
    c = NEUTRAL_RGB * (1 - r) + rgb * r
    return "#%02x%02x%02x" % tuple(int(x) for x in c.reshape(3))


def emotion_name(v, a):
    if math.hypot(v, a) < 0.2:
        return "neutral"
    ang = math.degrees(math.atan2(a, v)) % 360
    return min(EMOTION_RING, key=lambda nd: min(abs(ang - nd[1]), 360 - abs(ang - nd[1])))[0]


def _darker(hex_colour, k=0.72):
    return "#%02x%02x%02x" % tuple(int(int(hex_colour[i:i + 2], 16) * k) for i in (1, 3, 5))


BG, PANEL, TEXT, DIM = "#f4f4f6", "#ffffff", "#1c1c1e", "#5e5e66"
ACCENT, GUESS, YOURS, RED, GREEN = "#2f6fdf", "#8a8a94", "#e2620c", "#c62f2f", "#2e7d4f"


def load_exhibit_settings():
    st = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        try:
            st.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception as e:
            log(f"could not read {SETTINGS_PATH.name}: {e} - using defaults")
    else:
        try:
            SETTINGS_PATH.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
        except OSError:
            pass
    main = load_settings()
    st["model_path"] = st["model_path"] or main.get("model_path") or ""
    st["face_model_path"] = st["face_model_path"] or main.get("face_model_path") or ""
    if st["boost"] is None:
        st["boost"] = float(main.get("boost", 1.0) or 1.0)
    if st["brow_boost"] is None:
        st["brow_boost"] = float(main.get("brow_boost", 1.0) or 1.0)
    if st["lipsync"] is None:
        st["lipsync"] = float(main.get("rhubarb_strength", 0.3) or 0.0) if main.get("rhubarb_on", True) else 0.0
    return st


def save_exhibit_setting(key, value):
    """Writes one value back to exhibit_settings.json (the sliders use this)."""
    try:
        d = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")) if SETTINGS_PATH.exists() else dict(DEFAULTS)
        d[key] = value
        SETTINGS_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except Exception as e:
        log(f"could not save {key}: {e}")


# ------------------------------------------------------------------ lessons on top of the trained models
class Lessons:
    """Learns live from lessons (this input -> this output). Nothing is pre-trained: without lessons the output is
    neutral. The model file is only used for how the voice is measured (which features, and their scaling).

    learner "gp" (default): a Gaussian process with a neutral mean - output = neutral + k(x, lessons) @ alpha,
    with an RBF kernel (length = teach_reach x the typical distance between voice windows) and noise gp_noise.
    Each lesson is added to the Cholesky factor directly (no refit), so learning stays instant; near lessons the
    output follows what was taught closely, far from them it goes back to neutral.
    learner "kernel": the earlier soft blend - neutral counts 1, each lesson up to live_lesson_weight."""

    GP_CAP = 2000        # most lessons the GP keeps; past this the oldest quarter is dropped and it refactors

    store = None          # file the lessons are kept in
    lo, hi = 0.0, 1.0     # output range

    def __init__(self, inner, reach=0.35, max_lessons=6000, weight=0.4, learner="gp", noise=0.1):
        self.inner = inner
        self.weight = float(weight)
        self.max_lessons = int(max_lessons)
        self.gp = str(learner).lower() == "gp"
        self.noise = max(1e-4, float(noise))
        self._L = None           # GP: Cholesky factor of K + noise*I (a preallocated buffer, first n rows used)
        self._n = 0
        self._alpha = None       # GP: (K + noise*I)^-1 (Y - neutral), recomputed after new lessons
        self.lock = threading.Lock()
        self.F = self.Y = self.W = None
        self.takes = 0
        self.seconds = 0.0    # total teaching time, all takes
        self.this_take = 0
        self.sigma = self._estimate_sigma(reach)
        self._load()
        if self.gp:
            with self.lock:
                self._gp_rebuild()

    # ---- feature scaling a subclass may add (defaults: none)
    def _boost(self):
        return 1.0

    def _adjust_training(self, F):
        return F

    def _rescale_saved(self, F, ratio):
        pass

    # ---- what a subclass defines
    def _prior(self):
        """The neutral output (one row)."""
        raise NotImplementedError

    def _features(self, *inputs):
        raise NotImplementedError

    def _base(self, *inputs):
        raise NotImplementedError

    def _n_out(self):
        raise NotImplementedError

    # ---- shared
    def _estimate_sigma(self, reach):
        """Lesson reach, from the typical distance between the model's own training windows."""
        knn = getattr(self.inner, "_knn", None)
        F = getattr(knn, "_fit_X", None)
        if F is None:
            F = getattr(knn, "X_train_", None)
        if F is None or len(F) < 3:
            return 1.0
        F = self._adjust_training(np.asarray(F, dtype=float))
        idx = np.linspace(0, len(F) - 1, min(len(F), 400)).astype(int)
        S = F[idx]
        sq = (S * S).sum(1)
        d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * S @ S.T, 0))
        med = float(np.median(d[np.triu_indices(len(S), 1)])) or 1.0
        return max(1e-6, float(reach) * med)

    def _kern(self, A, B):
        d2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T, 0.0)
        return np.exp(-d2 / (2 * self.sigma ** 2))

    def _gp_rebuild(self):
        """Factorises from scratch (start-up, or after dropping old lessons). Call with the lock held."""
        self._L, self._n, self._alpha = None, 0, None
        if self.F is None or not len(self.F):
            return
        F = self.F[-self.GP_CAP:]
        self.F, self.Y, self.W = F, self.Y[-self.GP_CAP:], self.W[-self.GP_CAP:]
        K = self._kern(F, F)
        K[np.diag_indices_from(K)] += self.noise
        n = len(F)
        self._L = np.zeros((self.GP_CAP, self.GP_CAP))
        self._L[:n, :n] = np.linalg.cholesky(K)
        self._n = n

    def _gp_add(self, F_old, F_new):
        """Grows the Cholesky factor by the new lessons (block update, no refit). Lock held."""
        from scipy.linalg import solve_triangular
        n, m = self._n, len(F_new)
        if self._L is None:
            self._L = np.zeros((self.GP_CAP, self.GP_CAP))
        Knn = self._kern(F_new, F_new)
        Knn[np.diag_indices_from(Knn)] += self.noise
        if n:
            L = self._L[:n, :n]
            B = solve_triangular(L, self._kern(F_old, F_new), lower=True)
            C = np.linalg.cholesky(Knn - B.T @ B)
            self._L[n:n + m, :n] = B.T
        else:
            C = np.linalg.cholesky(Knn)
        self._L[n:n + m, n:n + m] = C
        self._n = n + m
        self._alpha = None

    def predict(self, *inputs):
        base = self._base(*inputs)
        if self.gp:
            return self._gp_predict(base, inputs)
        with self.lock:
            LF, LY, LW = self.F, self.Y, self.W
        if LF is None or not len(LF):
            return base
        F = self._features(*inputs)
        d2 = np.maximum((F * F).sum(1)[:, None] + (LF * LF).sum(1)[None, :] - 2.0 * F @ LF.T, 0.0)
        w = np.exp(-d2 / (2 * self.sigma ** 2)) * LW[None, :]
        return np.clip((base + w @ LY) / (1.0 + w.sum(1, keepdims=True)), self.lo, self.hi)

    def _gp_predict(self, base, inputs):
        from scipy.linalg import cho_solve
        with self.lock:
            n = self._n
            if not n:
                return base
            if self._alpha is None:
                self._alpha = cho_solve((self._L[:n, :n], True), self.Y[:n] - self._prior()[None, :])
            LF, alpha = self.F[:n], self._alpha
        F = self._features(*inputs)
        return np.clip(base + self._kern(F, LF) @ alpha, self.lo, self.hi)

    def learn(self, Y, *inputs):
        F = self._features(*inputs)
        W = np.full(len(F), self.weight)
        with self.lock:
            if self.gp:
                try:
                    if self._n + len(F) > self.GP_CAP:     # full: drop the oldest quarter and refactor
                        keep = self.GP_CAP * 3 // 4 - len(F)
                        self.F, self.Y, self.W = self.F[-keep:], self.Y[-keep:], self.W[-keep:]
                        self._gp_rebuild()
                    self._gp_add(self.F if self._n else None, F)
                except np.linalg.LinAlgError as e:   # numerically stuck: refactor with everything (rare)
                    log(f"GP update failed ({e}); refactoring")
                    self.F = F if self.F is None else np.vstack([self.F, F])
                    self.Y = Y if self.Y is None else np.vstack([self.Y, Y])
                    self.W = W if self.W is None else np.concatenate([self.W, W])
                    self._gp_rebuild()
                    self.this_take += len(F)
                    return
            self.F = F if self.F is None else np.vstack([self.F, F])
            self.Y = Y if self.Y is None else np.vstack([self.Y, Y])
            self.W = W if self.W is None else np.concatenate([self.W, W])
            if not self.gp and len(self.F) > self.max_lessons:
                self.F, self.Y, self.W = (a[-self.max_lessons:] for a in (self.F, self.Y, self.W))
            self.this_take += len(F)

    def finish_take(self):
        n, self.this_take = self.this_take, 0
        if n:
            with self.lock:
                self.takes += 1
            self._save()
        return n

    def forget(self):
        with self.lock:
            self.F = self.Y = self.W = None
            self.takes = 0
            self.seconds = 0.0
            self._L, self._n, self._alpha = None, 0, None
        self._save()

    def _save(self):
        with self.lock:
            F = self.F if self.F is not None else np.zeros((0, 0))
            Y = self.Y if self.Y is not None else np.zeros((0, 0))
            W = self.W if self.W is not None else np.zeros(0)
            n, secs = self.takes, self.seconds
        try:
            np.savez(self.store, F=F, Y=Y, W=W, takes=n, seconds=secs, sigma=self.sigma, boost=self._boost())
        except OSError as e:
            log(f"could not save lessons: {e}")

    def _load(self):
        if not self.store.exists():
            return
        try:
            z = np.load(self.store)
            F, Y = z["F"], z["Y"]
            if F.ndim == 2 and len(F):
                if F.shape[1] != self._probe_dim() or Y.shape[1] != self._n_out():
                    log(f"saved lessons in {self.store.name} are from a different model - starting fresh")
                    return
                saved = float(z["boost"]) if "boost" in z.files else 1.0
                if abs(saved - self._boost()) > 1e-9:        # lessons saved with another weighting: convert them
                    F = np.array(F, dtype=float)
                    self._rescale_saved(F, self._boost() / saved)
                self.F, self.Y, self.W = F, Y, z["W"]
            self.takes = int(z["takes"])
            self.seconds = float(z["seconds"]) if "seconds" in z.files else 0.0
        except Exception as e:
            log(f"could not load saved lessons: {e}")


class TaughtFace(Lessons):
    """The face model (2nd model): voice + emotion -> face. Learns: this moment -> the visitor's real face."""
    store = HERE / "face_lessons.npz"
    lo, hi = 0.0, 1.0
    emotion_boost = 3.0       # set from the settings before it is made

    def _emo_cols(self):
        n = len(self.inner._mu_a)          # the voice columns come first, then the 2 feeling columns
        return slice(n, n + 2)

    def _features(self, X, E):
        F = self.inner._features(X, E)
        F[:, self._emo_cols()] *= self.emotion_boost
        return F

    def _boost(self):
        return float(self.emotion_boost)

    def _adjust_training(self, F):
        F = F.copy()
        F[:, self._emo_cols()] *= self.emotion_boost
        return F

    def _rescale_saved(self, F, ratio):
        F[:, self._emo_cols()] *= ratio

    def _prior(self):
        # a neutral resting face (no pre-trained behaviour); everything comes from lessons
        return np.array([0.5 if n in HEAD_NAMES else 0.0 for n in self.inner.face_names], dtype=float)

    def _base(self, X, E):
        return np.tile(self._prior(), (len(X), 1))

    def _n_out(self):
        return len(self.inner.face_names)

    def _probe_dim(self):
        return self.inner._features(self.inner._mu_a[None, :], np.zeros((1, 2))).shape[1]


class TaughtEmotion(Lessons):
    """The emotion model (1st model): voice -> emotion. Learns: this moment of voice -> the feeling used while
    teaching (the visitor's facial expression mixed with the voice, or their dot)."""
    store = HERE / "emotion_lessons.npz"
    lo, hi = -1.0, 1.0

    def _features(self, X, S):
        return self.inner._features(X, S, np.zeros_like(S))

    def _prior(self):
        return np.zeros(2)   # a neutral feeling (no pre-trained behaviour); everything comes from lessons

    def _base(self, X, S):
        return np.zeros((len(X), 2))

    def _n_out(self):
        return 2

    def _probe_dim(self):
        z = np.zeros((1, 2))
        return self.inner._features(self.inner._mu[None, :], z, z).shape[1]


class AudioTap:
    """Stands in for LiveSession's recording queue: keeps the microphone sound only while teaching."""

    def __init__(self):
        self.on = False
        self.chunks = []

    def put(self, x):
        if self.on:
            self.chunks.append(x)

    def take(self):
        a = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        self.chunks = []
        return a


_FACE_SINK = {"session": None}


def _hook_face_points():
    """Wraps MediaPipe's FaceLandmarker (once) so every result it gives LiveSession's camera loop also leaves the
    face's bounding box (0..1, camera picture coordinates) on the current session as session.face_box. The main
    tool is not changed; this only listens in, in this process."""
    try:
        from mediapipe.tasks.python import vision
    except Exception as e:
        log(f"face box: mediapipe not available ({e})")
        return
    if getattr(vision.FaceLandmarker, "_exhibit_hooked", False):
        return
    original = vision.FaceLandmarker.create_from_options

    def create_from_options(options):
        detector = original(options)

        class Listening:
            def __getattr__(self, name):
                return getattr(detector, name)

            def detect_for_video(self, image, ts):
                res = detector.detect_for_video(image, ts)
                s = _FACE_SINK["session"]
                if s is not None:
                    try:
                        if res.face_landmarks:
                            pts = res.face_landmarks[0]
                            xs = [p.x for p in pts]
                            ys = [p.y for p in pts]
                            s.face_box = (min(xs), min(ys), max(xs), max(ys), time.perf_counter())
                    except Exception:
                        pass
                return res

        return Listening()

    vision.FaceLandmarker.create_from_options = create_from_options
    vision.FaceLandmarker._exhibit_hooked = True


def make_session(model, emotion, face, window_s, hop_s, face_share, **kw):
    """LiveSession with the exhibition's two modes (see the top of this file)."""
    from facepipeline.live.live_session import LiveSession
    from facepipeline.models.personalized_knn import expand_context

    class _Session(LiveSession):
        teaching = False         # set by the window while a visitor is teaching
        override = None          # the visitor's orange dot (teaching only)
        silent = True            # True until the first window has been analysed
        used_camera = False      # whether the camera fed the latest prediction
        auto_emotion = None      # the emotion before any dot (for the grey dot)

        def _process_loop(self):
            pre_roll = 0.2
            next_t = self.window_s
            names = list(self.model.face_names)
            while not self._stop.is_set():
                with self._lock:
                    have = self._audio_n / SAMPLE_RATE
                if have < next_t:
                    time.sleep(0.005)
                    continue
                if have - next_t > 1.0:
                    next_t = have
                teaching = self.teaching
                chunk, _n = self._latest_audio(self.window_s + pre_roll)
                t_proc = time.perf_counter()
                ser_win, _n = self._latest_audio(self.ser_context_s)
                with self._lock:
                    self._ser_req = ser_win
                self._ser_event.set()
                x = self._features(chunk, pre_roll=max(0.0, len(chunk) / SAMPLE_RATE - self.window_s))
                k = int(getattr(self.model, "context", 0) or 0)
                self._x_hist.append(x)
                X = expand_context(np.array(self._x_hist), k)[-1:] if k else x[None, :]
                with self._lock:
                    S = np.array([self.voice_va], dtype=float)
                    face_va = self.face_va if (teaching and self.camera_index is not None) else None
                    cam = dict(self.cam_values) if (teaching and self.cam_values) else None
                # 1st model: the emotion from the voice (with what it has learned)
                e_voice = emotion.predict(X, S)[0]
                if face_va is not None:
                    auto = face_share * np.array(face_va, dtype=float) + (1 - face_share) * e_voice
                else:
                    auto = e_voice
                ov = self.override        # the visitor's dot: in Listening it only steers (nothing learns)
                e = np.array(ov, dtype=float) if ov is not None else auto
                self._e_hist.append(e)
                e = np.mean(self._e_hist, axis=0)
                # 2nd model: the face from the voice + that emotion (with what it has learned)
                y = face.predict(X, e[None, :])[0]
                if teaching:
                    # both models learn while teaching: voice -> the feeling used now (1st), and
                    # voice + feeling -> the visitor's real face (2nd)
                    if face_va is not None or ov is not None:
                        emotion.learn(e[None, :], X, S)
                    if cam:
                        target = np.array([cam.get(n, y[i]) for i, n in enumerate(names)], dtype=float)
                        face.learn(target[None, :], X, e[None, :])
                self._f_hist.append(y)
                y = np.mean(self._f_hist, axis=0)
                t_mid = next_t - self.window_s / 2
                with self._lock:
                    self.emotion = (float(e[0]), float(e[1]))
                    self.auto_emotion = (float(auto[0]), float(auto[1]))
                    self.used_camera = face_va is not None or cam is not None
                    self.silent = False
                    self._pred_prev, self._pred_cur = self._pred_cur, (t_mid, y)
                    self.windows_done += 1
                    self.last_proc_ms = (time.perf_counter() - t_proc) * 1000
                next_t += self.hop_s

    _hook_face_points()
    session = _Session(model, window_s, hop_s, **kw)
    session.face_box = None
    _FACE_SINK["session"] = session
    return session


class FrameWriter:
    """Saves the live camera picture (already read by LiveSession for tracking) to an .mp4 while teaching.
    Frames follow the wall clock so the video stays in step with the .wav saved alongside."""

    FPS = 25.0

    def __init__(self, session, path):
        self.session, self.path = session, str(path)
        self.t0 = time.time()
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        import cv2
        writer, written = None, 0
        try:
            while not self._stop.is_set():
                with self.session._lock:
                    frame = self.session.cam_frame
                if frame is None:
                    time.sleep(0.02)
                    continue
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, (w, h))
                target = int((time.time() - self.t0) * self.FPS) + 1
                while written < target:
                    writer.write(frame)
                    written += 1
                time.sleep(0.5 / self.FPS)
        except Exception as e:
            self.error = str(e)
            log(f"video writer: {e}")
        finally:
            if writer is not None:
                writer.release()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)


# ------------------------------------------------------------------ the kiosk window
class Exhibit(tk.Tk):
    def __init__(self):
        super().__init__()
        self.st = load_exhibit_settings()
        self.title("Teach the face")
        self.configure(bg=BG)
        self.attributes("-fullscreen", bool(self.st["fullscreen"]))

        self.session = None
        self.model = None
        self.face = None
        self.emotion = None
        self.hop = 0.25
        self.tap = AudioTap()
        self.camera_ok = bool(self.st["camera_on"])
        self.mode = "listen"         # listen | teach
        self.choice = None           # the visitor's orange dot (teaching only)
        self.last_taught = 0         # lesson windows from the last teaching
        self.rec_started = 0.0
        self.last_touch = time.time()
        self.writer = None
        self.rec_paths = None
        self._space_down = False
        self._dragging = False
        self._mouth = 0.0
        self._shown = {"voice": {}, "cam": {}}
        self._last_drawn = {"voice": {}, "cam": {}}
        self._last_frame_t = time.perf_counter()
        self._cam_label_state = None
        self.preview = self.preview_box = self.preview_tag = None
        self._pv_size = None
        self._pv_t = 0.0
        self._gear_taps = []
        self._blink = None
        self._menu_away = 0.0
        self._cam_sig = None          # to tell whether someone is in front of the camera
        self._face_seen = 0.0
        self._sound_seen = 0.0
        self._script_active = None
        self._feel_shown = {}
        self._flow_state = None

        self._build_ui()
        self.bind("<Escape>", lambda e: self.attributes("-fullscreen", not self.attributes("-fullscreen")))
        self.bind("<Control-q>", lambda e: self._quit())
        self.bind("<Control-Shift-R>", lambda e: self._forget())
        self.bind("<Control-Shift-r>", lambda e: self._forget())
        self.bind("<Control-h>", lambda e: self._toggle_menu())
        self.bind("<KeyPress-space>", self._space_press)
        self.bind("<KeyRelease-space>", lambda e: setattr(self, "_space_down", False))
        self.report_callback_exception = lambda kind, value, tb: log(
            "UI " + "".join(traceback.format_exception(kind, value, tb)))
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(200, self._start)

    # ================================================================== layout
    def _build_ui(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=40, pady=(22, 4))
        tk.Label(top, text=self.st["title"], bg=BG, fg=TEXT, font=("Helvetica", 32, "bold")).pack(side="left")
        # the camera status, big and always on screen (green = not recording, red = recording and teaching)
        self.cam_pill = tk.Label(top, text="", fg="white", bg=GREEN, font=("Helvetica", 18, "bold"),
                                 padx=20, pady=8)
        self.cam_pill.pack(side="left", padx=(40, 0))
        # the staff menu: a small, faint gear. It opens only when held down (a visitor's tap does nothing).
        self.gear = tk.Label(top, text="⚙", bg=BG, fg="#c4c4ca", font=("Helvetica", 18), cursor="hand2")
        self.gear.pack(side="right")
        self.gear.configure(padx=10, pady=4)
        self.gear.bind("<ButtonPress-1>", self._gear_tap)
        self.count_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.count_var, bg=BG, fg=DIM, font=("Helvetica", 16),
                 justify="right").pack(side="right", padx=(0, 18))
        self._build_menu()

        mid = tk.Frame(self, bg=BG)
        mid.pack(fill="both", expand=True, padx=40, pady=(6, 0))
        from facepipeline.panel.face_view import FaceViewPane
        px = int(self.st["face_size_px"])
        self.faces = {}
        self.feel_widgets = {}
        heads = {"cam": self.st["tracked_face_model_path"] or self.st["face_model_path"],
                 "voice": self.st["face_model_path"]}
        titles = {"cam": ("Your face", "copied from the camera"),
                  "voice": ("The face from your voice", "learned live from visitors")}
        for key in ("cam", "voice"):
            col = tk.Frame(mid, bg=BG)
            col.pack(side="left", padx=(0, 20))
            trow = tk.Frame(col, bg=BG)
            trow.pack(fill="x")
            tk.Label(trow, text=titles[key][0], bg=BG, fg=TEXT, font=("Helvetica", 20, "bold")).pack(side="left")
            # the feeling this face reads right now, in its colour (camera: your expression; voice: the feeling used)
            lab = tk.Label(trow, text="", bg=BG, fg=DIM, font=("Helvetica", 18, "bold"))
            lab.pack(side="right")
            tk.Label(col, text=titles[key][1], bg=BG, fg=DIM, font=("Helvetica", 14)).pack(anchor="w")
            # a frame around each face in the colour of the feeling it reads
            frame = tk.Frame(col, bg="#b8b8c0", padx=6, pady=6)
            frame.pack(pady=(6, 0))
            self.feel_widgets[key] = (frame, lab)
            holder = tk.Frame(frame, bg=BG, width=px, height=px)
            holder.pack()
            holder.pack_propagate(False)
            fv = FaceViewPane(holder, model_path=heads[key] or None, bg=BG, panel=PANEL, compact=True,
                              wheel_zoom=False)
            fv.FRAME_S = 1.0 / float(self.st["face_fps"])
            fv.pack(fill="both", expand=True)
            kids = fv.winfo_children()
            if kids:
                kids[0].pack_forget()   # hide the 'Choose head' / 'Reset view' bar
            self.faces[key] = fv
            if key == "cam":
                self.cam_note = tk.Label(col, text="", bg=BG, fg=DIM, font=("Helvetica", 13))
                self.cam_note.pack(anchor="w")
            else:
                # always says whether the camera feeds this face right now
                self.cam_used = tk.Label(col, text="", bg=BG, font=("Helvetica", 15, "bold"), anchor="w",
                                         justify="left", wraplength=px)
                self.cam_used.pack(anchor="w", pady=(6, 0))

        right = tk.Frame(mid, bg=BG)
        right.pack(side="left", fill="y")
        mapcol = tk.Frame(right, bg=BG)
        mapcol.pack(side="left", fill="y")
        tk.Label(mapcol, text="Feelings map", bg=BG, fg=TEXT, font=("Helvetica", 20, "bold")).pack(anchor="w")
        # "Feeling now: <where it comes from>" (the source in bold), then a short tip underneath
        hint = tk.Frame(mapcol, bg=BG)
        hint.pack(anchor="w", fill="x")
        hrow = tk.Frame(hint, bg=BG)
        hrow.pack(anchor="w")
        tk.Label(hrow, text="Feeling now:", bg=BG, fg=DIM, font=("Helvetica", 14)).pack(side="left", anchor="n")
        self.hint_source = tk.Label(hrow, text="", bg=BG, fg=TEXT, font=("Helvetica", 14, "bold"), justify="left",
                                    wraplength=362)
        self.hint_source.pack(side="left", anchor="n", padx=(4, 0))
        self.map_hint = tk.Label(hint, text="", bg=BG, fg=DIM, font=("Helvetica", 14), justify="left",
                                 wraplength=440)
        self.map_hint.pack(anchor="w")
        self.pad = tk.Canvas(mapcol, width=460, height=360, bg=BG, highlightthickness=0)
        self.pad.pack(pady=(6, 0))
        self.pad.bind("<ButtonPress-1>", self._pad_touch)
        self.pad.bind("<B1-Motion>", self._pad_touch)
        self.pad.bind("<ButtonRelease-1>", lambda e: setattr(self, "_dragging", False))
        self.level = tk.Canvas(mapcol, width=460, height=8, bg="#e4e4e8", highlightthickness=0)
        self.level.pack(pady=(10, 0))
        # the two big buttons, below the feelings map
        row = tk.Frame(mapcol, bg=BG)
        row.pack(anchor="w", pady=(14, 0))
        self.teach_btn = tk.Button(row, text="Start teaching", bg=ACCENT, fg="white", activebackground="#2559b5",
                                   activeforeground="white", command=self._teach_toggle,
                                   font=("Helvetica", 20, "bold"), relief="flat", bd=0, padx=28, pady=14,
                                   cursor="hand2", takefocus=0)
        self.teach_btn.pack(side="left", padx=(0, 14))
        self.clear_btn = tk.Button(row, text="Clear my dot", command=self._clear_choice,
                                   font=("Helvetica", 16), relief="flat", bd=0, padx=20, pady=12, bg="#e4e4e8",
                                   fg=TEXT, cursor="hand2", takefocus=0)
        # the note about recording, under the buttons
        self.consent = tk.Frame(mapcol, bg=BG)
        tk.Label(self.consent, bg=BG, fg=DIM, font=("Helvetica", 12), justify="left", anchor="w",
                 wraplength=460, text="Please note: while teaching, your face and voice are recorded and kept "
                                      "for this research project. Ask us if you'd like your recording deleted."
                 ).pack(anchor="w")
        self.rec_label = tk.Label(self.consent, text="", bg=BG, fg=RED, font=("Helvetica", 12, "bold"))
        self.rec_label.pack(anchor="w")
        # the short description, beside the feelings map
        side = tk.Frame(right, bg=BG)
        side.pack(side="left", anchor="n", padx=(14, 0), pady=(84, 0))
        self.sub_var = tk.StringVar(value="Getting ready...")
        tk.Label(side, textvariable=self.sub_var, bg=BG, fg=DIM, font=("Helvetica", 14), justify="left",
                 anchor="nw", wraplength=270).pack(anchor="w")
        # what is happening right now: a very simple version of the pipeline, lit up as it works
        self.flow = tk.Canvas(side, width=290, height=296, bg=BG, highlightthickness=0)
        self.flow.pack(anchor="w", pady=(14, 0))
        # switch to the recorded demo (exhibition/test_with_videos.py); the demo has the same button back
        self.switch_btn = tk.Button(side, text="Watch the recorded demo", command=self._switch_to_demo,
                                    font=("Helvetica", 14), relief="flat", bd=0, padx=16, pady=8, bg="#e4e4e8",
                                    fg=TEXT, cursor="hand2", takefocus=0)
        self.switch_btn.pack(anchor="w", pady=(12, 0))

        # ---- the bottom box: what is happening, and the buttons (red frame while the camera records)
        bottom = self.bottom = tk.Frame(self, bg=PANEL, highlightthickness=1, highlightbackground="#dde1e8")
        bottom.pack(fill="x", padx=40, pady=(6, 14))
        self._build_preview()          # the live camera picture, on the left of this box
        left = tk.Frame(bottom, bg=PANEL)
        left.pack(side="left", fill="both", expand=True)
        self.head_var = tk.StringVar(value="")
        tk.Label(left, textvariable=self.head_var, bg=PANEL, fg=TEXT, font=("Helvetica", 26, "bold"),
                 anchor="w").pack(fill="x", padx=24, pady=(10, 0))
        # the text to read aloud: scrolls up slowly while someone is teaching or in front of the camera
        self.script_text = self._load_script()
        # the current section's subtitle stays pinned on top while its text scrolls underneath
        self.script_head = tk.Label(left, text="", bg=PANEL, fg=DIM, font=("Helvetica", 15, "bold"), anchor="w")
        self.script_head.pack(fill="x", padx=24, pady=(2, 0))
        self.scroll_c = tk.Canvas(left, height=166, bg=PANEL, highlightthickness=0)
        self.scroll_c.pack(fill="x", padx=24, pady=(2, 10))
        self._script_lines = None      # laid out on the first frame (needs the font measured)
        self._draw_pad()
        self._show_texts()
        self._show_camera_use()

    def _build_preview(self):
        """The live camera picture, on the left of the bottom box (below 'Your face'), framed in the camera-status colour."""
        if int(self.st["camera_preview_px"]) <= 0 or not self.camera_ok:
            return
        pw = int(self.st["camera_preview_px"])
        self.preview_box = tk.Frame(self.bottom, bg=GREEN, padx=4, pady=4)
        self.preview_box.pack(side="left", padx=(10, 0), pady=6)
        self._pv_blank = tk.PhotoImage(width=pw, height=pw * 9 // 16)
        self.preview = tk.Label(self.preview_box, image=self._pv_blank, bg="#000000", bd=0)
        self.preview.pack()
        self.preview_tag = tk.Label(self.preview_box, text="", bg=GREEN, fg="white", font=("Helvetica", 12, "bold"))
        self.preview_tag.pack(fill="x")

    # ================================================================== the staff menu
    def _build_menu(self):
        """Sliders, Reset view and Clear learning, hidden from visitors. Floats over the top-right corner."""
        btn = dict(font=("Helvetica", 13), relief="flat", bd=0, padx=14, pady=7, bg="#e4e4e8", fg=TEXT,
                   cursor="hand2", takefocus=0)
        m = self.menu = tk.Frame(self, bg=PANEL, highlightthickness=1, highlightbackground="#c9ccd4",
                                 padx=20, pady=14)
        head = tk.Frame(m, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text="Staff menu", bg=PANEL, fg=TEXT, font=("Helvetica", 16, "bold")).pack(side="left")
        tk.Button(head, text="Close", command=self._toggle_menu, **btn).pack(side="right")
        # post-processing of the voice face; saved to exhibit_settings.json
        for key, label, lo, hi, res in (("lipsync", "Lip-sync", 0.0, 1.0, 0.02),
                                         ("brow_boost", "Boost brows", 1.0, 5.0, 0.05),
                                         ("boost", "Boost all", 0.5, 2.0, 0.01),
                                         ("script_speed", "Script scroll speed", 0.0, 40.0, 1.0)):
            tk.Label(m, text=label, bg=PANEL, fg=DIM, font=("Helvetica", 12)).pack(anchor="w", pady=(10, 0))
            var = tk.DoubleVar(value=float(self.st[key]))
            sc = tk.Scale(m, from_=lo, to=hi, resolution=res, orient="horizontal", length=300, variable=var,
                          showvalue=True, bg=PANEL, fg=TEXT, highlightthickness=0, troughcolor="#e4e4e8", bd=0,
                          takefocus=0, font=("Helvetica", 10),
                          command=lambda v, k=key: self.st.__setitem__(k, float(v)))
            sc.pack(anchor="w")
            sc.bind("<ButtonRelease-1>", lambda e, k=key: save_exhibit_setting(k, float(self.st[k])))
        row = tk.Frame(m, bg=PANEL)
        row.pack(fill="x", pady=(14, 0))
        tk.Button(row, text="Reset view", command=self._reset_views, **btn).pack(side="left")
        tk.Button(row, text="Clear learning", command=self._forget, **btn).pack(side="left", padx=(8, 0))
        tk.Label(m, text="Closes by itself after 30 s without the mouse on it.  Ctrl+H opens / closes it.",
                 bg=PANEL, fg=DIM, font=("Helvetica", 10)).pack(anchor="w", pady=(10, 0))

    def _gear_tap(self, e):
        """The staff menu opens after menu_taps quick taps on the gear (within 2 s), so a visitor's tap does nothing."""
        now = time.time()
        self._gear_taps = [t for t in self._gear_taps if now - t < 2.0] + [now]
        if len(self._gear_taps) >= max(1, int(self.st["menu_taps"])):
            self._gear_taps = []
            self._toggle_menu()

    def _toggle_menu(self):
        if self.menu.winfo_ismapped():
            self.menu.place_forget()
        else:
            self.menu.place(relx=1.0, x=-40, y=70, anchor="ne")
            self.menu.lift()
            self._menu_away = time.time()

    def _menu_autoclose(self):
        """Closes the staff menu after 30 s without the mouse over it (so it isn't left open for visitors)."""
        if not self.menu.winfo_ismapped():
            return
        try:
            w = self.winfo_containing(*self.winfo_pointerxy())
        except Exception:
            w = None
        if w is not None and str(w).startswith(str(self.menu)):
            self._menu_away = time.time()
        elif time.time() - self._menu_away > 30:
            self.menu.place_forget()

    def _show_texts(self):
        n = int(self.st["max_record_seconds"])
        if self.mode == "teach":
            head = "Teaching...  (camera on)"
            sub = ("Speak with feeling - read the text below if you like. The face learns from your real face "
                   "and expression (or your dot). Press Stop when you're done.")
        elif self.last_taught:
            head = "Thank you - the face learned from you"
            sub = ("It's back to your voice only. Talk and see if it moves more like you now - or drag the dot "
                   "to try a feeling, or teach it more.")
        else:
            head = "Talk to the face"
            sub = (f"It listens and makes a face from your voice only - no camera. Drag the dot to try a "
                   f"feeling, or press Start teaching to teach it with your face (up to {n} s).")
        self.head_var.set(head)
        self.sub_var.set(sub)
        if self.mode == "teach":
            self.teach_btn.configure(text=f"Stop  ({n} s)", bg=RED, activebackground="#a32626")
        else:
            self.teach_btn.configure(text="Start teaching", bg=ACCENT, activebackground="#2559b5",
                                     state="normal" if self.camera_ok else "disabled")
        if self.choice is not None:
            self.clear_btn.pack(side="left", padx=(0, 14))
        else:
            self.clear_btn.pack_forget()
        if self.st["record_with_consent"] and self.camera_ok:
            self.consent.pack(anchor="w", pady=(10, 0))
        else:
            self.consent.pack_forget()
        self._show_map_hint()

    def _show_map_hint(self, quiet=None):
        """The line above the feelings map: where the feeling the face uses comes from right now."""
        if quiet is None:
            quiet = getattr(self, "_hint_quiet", False)
        self._hint_quiet = quiet
        if self.mode == "teach":
            hint = (("your dot", "The face learns it with your voice.") if self.choice is not None else
                    ("your expression (camera) + your voice", "Drag your dot to set it yourself."))
        elif self.choice is not None:
            hint = ("your dot (trying it - not learning)", "It drifts back to your voice.")
        elif quiet:
            hint = ("none - waiting for a voice", "Drag the dot to try a feeling.")
        else:
            hint = ("from your voice", "Drag the dot to try a feeling.")
        if hint != getattr(self, "_hint_shown", None):
            self._hint_shown = hint
            self.hint_source.configure(text=hint[0])
            self.map_hint.configure(text=hint[1])

    def _show_camera_use(self, silent=False):
        """Whether the camera is recording and feeding the models, shown in four places: the badge at the top,
        the frame around the camera picture, the label under the right-hand face, and the bottom box."""
        if not self.camera_ok:
            state = "none"
        elif self.mode == "teach":
            state = "dot" if self.choice is not None else "cam"
        else:
            state = "try" if self.choice is not None else "voice"
        if state == self._cam_label_state:
            return
        self._cam_label_state = state
        teach = state in ("dot", "cam")
        grey = "#8a8a94"
        if state == "dot":
            self.cam_used.configure(text="Camera: ON - both models learning. Feeling: your dot.", fg=RED)
        elif state == "cam":
            self.cam_used.configure(text="Camera: ON - both models learning. Feeling: your expression + voice.",
                                    fg=RED)
        elif state == "voice":
            self.cam_used.configure(text="Camera: not used - voice only", fg=GREEN)
        elif state == "try":
            self.cam_used.configure(text="Camera: not used. Feeling: your dot (not learning)",
                                    fg=GREEN)
        else:
            self.cam_used.configure(text="No camera - voice only", fg=DIM)
        if teach:
            pill, colour = "●  Camera ON  ·  recording and teaching", RED
        elif state == "voice":
            pill, colour = "Camera not recording  ·  the face uses your voice only", GREEN
        elif state == "try":
            pill, colour = "Camera not recording  ·  trying a feeling, not learning", GREEN
        else:
            pill, colour = "No camera  ·  voice only", grey
        self.cam_pill.configure(text=pill, bg=colour)
        self._blink = None
        self.bottom.configure(highlightbackground=RED if teach else "#dde1e8", highlightthickness=4 if teach else 1)
        if self.preview_box is not None:
            tag = "●  REC  ·  recording" if teach else (
                "Live camera  ·  not recording" if state in ("voice", "try") else "No camera")
            self.preview_box.configure(bg=colour)
            self.preview_tag.configure(bg=colour, text=tag)

    def _blink_recording(self):
        """While recording, the top badge and the camera picture's frame pulse."""
        if self.mode != "teach" or not self.camera_ok:
            return
        on = int(time.time() * 2) % 2 == 0
        if on == self._blink:
            return
        self._blink = on
        colour = RED if on else "#8f1f1f"
        self.cam_pill.configure(bg=colour)
        if self.preview_box is not None:
            self.preview_box.configure(bg=colour)
            self.preview_tag.configure(bg=colour)

    def _show_preview(self, frame):
        """The live camera picture (mirrored, like a mirror), about 12 times a second."""
        if self.preview is None:
            return
        now = time.perf_counter()
        if now - self._pv_t < 0.1:
            return
        self._pv_t = now
        if frame is None or not self.camera_ok:
            return
        import cv2
        from PIL import Image, ImageTk
        h, w = frame.shape[:2]
        if self._pv_size is None:
            pw = int(self.st["camera_preview_px"])
            self._pv_size = (pw, max(1, int(pw * h / w)))
        img = cv2.resize(frame, self._pv_size, interpolation=cv2.INTER_AREA)   # shrink first, then flip
        img = cv2.flip(img, 1)
        try:
            self._draw_face_box(img)
        except Exception as e:    # the box is extra; never let it stop the picture
            log(f"face box: {e}")
            self._box_off = True
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self._pv_photo = ImageTk.PhotoImage(img)
        self.preview.configure(image=self._pv_photo)

    def _draw_face_box(self, img):
        """A box around the face MediaPipe is tracking (the face 'Your face' copies), in the colour of the feeling
        the camera reads, with its name. Uses MediaPipe's own face points, so it costs nothing extra and works as
        far away as the tracking does. img is the small, mirrored camera picture."""
        if getattr(self, "_box_off", False) or self.session is None:
            return
        import cv2
        fb = getattr(self.session, "face_box", None)
        if fb is None or time.perf_counter() - fb[4] > 0.5:
            return
        h, w = img.shape[:2]
        pad = 0.08 * (fb[2] - fb[0])                  # a little room around the face points
        x0 = int((1 - min(1.0, fb[2] + pad)) * w)     # mirrored, like the picture
        x1 = int((1 - max(0.0, fb[0] - pad)) * w)
        y0 = int(max(0.0, fb[1] - pad) * h)
        y1 = int(min(1.0, fb[3] + pad) * h)
        name, col = self._feel_shown.get("cam", ("", "#b8b8c0"))
        bgr = tuple(int(col[i:i + 2], 16) for i in (5, 3, 1))
        cv2.rectangle(img, (x0, y0), (x1, y1), bgr, 3)
        if name:
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = y0 - 6 if y0 - th - 10 > 0 else y1 + th + 6
            cv2.rectangle(img, (x0, ty - th - 4), (x0 + tw + 8, ty + 4), bgr, -1)
            cv2.putText(img, name, (x0 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # ================================================================== start-up
    def _start(self):
        from facepipeline.models.personalized_knn import PersonalizedKNN
        path = self.st["model_path"]
        if not path or not Path(path).exists():
            self.sub_var.set(f"No trained model found ({path or 'none set'}). Set model_path in "
                             f"exhibition/{SETTINGS_PATH.name}.")
            return
        self.sub_var.set("Loading the models and the camera (about a minute the first time)...")
        self.update_idletasks()
        try:
            self.model = PersonalizedKNN.load(path)
            if getattr(self.model, "emotion_model", None) is None:
                raise RuntimeError("this model has no emotion model - train it in the panel first")
            learner = dict(learner=self.st["learner"], noise=self.st["gp_noise"])
            TaughtFace.emotion_boost = float(self.st["emotion_boost"])
            self.face = TaughtFace(self.model, self.st["teach_reach"], self.st["max_lessons"],
                                   self.st["live_lesson_weight"], **learner)
            self.emotion = TaughtEmotion(self.model.emotion_model, self.st["teach_reach"], self.st["max_lessons"],
                                         self.st["live_lesson_weight"], **learner)
            log(f"learner: {'Gaussian process' if self.face.gp else 'kernel blend'}")
            self.hop = float(self.model.meta["hop"])
            self._open_session()
        except Exception as e:
            log("start " + traceback.format_exc())
            self.sub_var.set(f"Could not start: {e}")
            return
        self._count()
        self._show_texts()
        self.after(40, self._tick)

    def _find_camera(self):
        """Opens camera_index with OpenCV's default way first, then DirectShow, then Media Foundation (some
        Windows cameras only work with one of them). Returns the code that worked (passed on to OpenCV as is),
        or None. Done once; every try is written to exhibit_log.txt."""
        if getattr(self, "_cam_code", "unset") != "unset":
            return self._cam_code
        import cv2
        idx = int(self.st["camera_index"])
        self._cam_code = None
        for name, code in (("default", idx), ("DirectShow", cv2.CAP_DSHOW + idx),
                           ("Media Foundation", cv2.CAP_MSMF + idx)):
            ok = False
            try:
                cap = cv2.VideoCapture(code)
                ok = bool(cap.isOpened()) and bool(cap.read()[0])
                cap.release()
            except Exception as e:
                log(f"camera {idx} ({name}): {e}")
            log(f"camera {idx} ({name}): {'works' if ok else 'no picture'}")
            if ok:
                self._cam_code = code
                break
        return self._cam_code

    def _open_session(self):
        meta = self.model.meta
        cam = None
        if self.camera_ok:
            cam = self._find_camera()
            if cam is None:     # carry on without the camera (voice only, teaching off)
                self.camera_ok = False
                self.cam_note.configure(text=f"(camera {self.st['camera_index']} not found - teaching is off. "
                                             f"Try exhibition\\FindCamera.cmd)")
                if self.preview_box is not None:
                    self.preview.configure(image=self._pv_blank)
                self._show_texts()
                self._show_camera_use()
        self.session = make_session(self.model, self.emotion, self.face, meta["window"], meta["hop"],
                                    float(self.st["teach_face_share"]),
                                    audio_device=self.st["audio_device"], camera_index=cam, face_sample_fps=2.0)
        self.session._wav_q = self.tap   # LiveSession hands each sound block to this while running
        self.session.start()

    def _restart(self):
        try:
            self._open_session()
        except Exception as e:
            log(f"restart: {e}")
            self.sub_var.set(f"Microphone problem: {e}")
            self.after(5000, self._restart)

    # ================================================================== teaching
    def _teach_toggle(self):
        if self.mode == "teach":
            self._teach_stop()
        else:
            self._teach_start()

    def _teach_start(self):
        if self.session is None or not self.camera_ok:
            return
        self.last_touch = time.time()
        self.choice = None
        self.face.this_take = 0
        self.emotion.this_take = 0
        self.tap.chunks = []
        self.tap.on = True
        self.session.override = None
        self.session.teaching = True
        self.rec_started = time.time()
        self._start_recording()
        self.mode = "teach"
        self._show_texts()

    def _teach_stop(self):
        if self.mode != "teach":
            return
        if self.session:
            self.session.teaching = False
            self.session.override = None
        self.choice = None
        self.tap.on = False
        n_emotion = self.emotion.finish_take()
        if self.face.this_take:
            self.face.seconds += max(0.0, min(time.time() - self.rec_started, float(self.st["max_record_seconds"])))
        self.last_taught = self.face.finish_take() or n_emotion
        self._stop_recording()
        self.tap.take()
        self._note_recording(taught_seconds=round(self.last_taught * self.hop, 2))
        self._count()
        self.mode = "listen"
        self.last_touch = time.time()
        self._show_texts()

    def _pad_touch(self, e):
        if self.session is None:
            return              # outside teaching the dot only tries a feeling: it steers the face, nothing learns
        self.last_touch = time.time()
        self._dragging = True
        first = self.choice is None
        self.choice = self._from_pad(e.x, e.y)
        self.session.override = self.choice
        if first:
            self._show_texts()

    def _clear_choice(self):
        self.last_touch = time.time()
        self.choice = None
        if self.session:
            self.session.override = None
        self._show_texts()

    def _drift(self, target):
        """The orange dot slowly drifts towards the feeling the face would use on its own (reaching it in about
        dot_drift_seconds), so a visitor's push fades. Not while the dot is being dragged."""
        now = time.perf_counter()
        dt, self._last_frame_t = now - self._last_frame_t, now
        if self.choice is None or target is None or self._dragging:
            return
        T = max(0.5, float(self.st["dot_drift_seconds"]))
        k = 1.0 - math.exp(-dt * 3.0 / T)
        v = self.choice[0] + (target[0] - self.choice[0]) * k
        a = self.choice[1] + (target[1] - self.choice[1]) * k
        if math.hypot(target[0] - v, target[1] - a) < 0.03:
            self._clear_choice()
            return
        self.choice = (v, a)
        if self.session:
            self.session.override = self.choice

    def _reset_views(self):
        for fv in self.faces.values():
            fv.reset_view()

    def _space_press(self, e):
        if self._space_down:
            return
        self._space_down = True
        self._teach_toggle()

    # ================================================================== every frame
    def _tick(self):
        t = time.perf_counter()
        # watchdog: if the window stops ticking for 5 s, every thread's stack goes to the log. Re-armed once a
        # second (re-arming restarts a thread, so not every frame).
        if _LOG and t - getattr(self, "_watchdog_t", 0.0) > 1.0:
            self._watchdog_t = t
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(5, file=_LOG)
        try:
            self._frame()
        except Exception:
            log("frame " + traceback.format_exc())
        ms = (time.perf_counter() - t) * 1000
        if ms > 150:
            log(f"slow frame: {ms:.0f} ms ({self.mode})")
        self.after(40, self._tick)

    def _frame(self):
        s = self.session
        if s is None:
            return
        snap = s.snapshot()
        if snap["error"]:
            err = str(snap["error"])
            log(f"live error, restarting: {err}")
            try:
                s.stop()
            except Exception:
                pass
            self.session = None
            if "camera" in err.lower() and self.camera_ok:
                self.camera_ok = False   # carry on without the camera rather than restarting forever
                self.cam_note.configure(text="(camera not available - teaching is off)")
                if self.mode == "teach":
                    self.mode = "listen"
                if self.preview_box is not None:
                    self.preview.configure(image=self._pv_blank)
                self._show_texts()
                self._show_camera_use()
            self.after(1500, self._restart)
            return
        silent = bool(s.silent)
        if self.mode == "teach":
            left = float(self.st["max_record_seconds"]) - (time.time() - self.rec_started)
            if left <= 0:
                self._teach_stop()
                return
            label = f"Stop  ({int(left) + 1} s)"
            if label != getattr(self, "_btn_label", None):
                self._btn_label = label
                self.teach_btn.configure(text=label)
        # no input for a few seconds -> that face goes back to its resting face
        now = time.perf_counter()
        rest_s = float(self.st["rest_after_seconds"])
        self._note_face(snap.get("cam_values") if self.camera_ok else None)
        if snap["level"] > float(self.st["quiet_level"]):
            self._sound_seen = now
        voice_idle = now - self._sound_seen > rest_s and self.choice is None and self.mode != "teach"
        face_gone = now - self._face_seen > rest_s
        self._show_map_hint(quiet=silent or voice_idle)
        voice = None if (silent or voice_idle) else s.face_values()
        self._drift(s.auto_emotion)
        shown_emotion = None if (silent or voice_idle) else s.emotion
        voice = self._lipsync(voice or self._rest(), 0.0 if (silent or voice_idle) else snap["level"])
        self._show_face("voice", self._boost(voice, self.st["boost"], self.st["brow_boost"]))
        cam = snap["cam_values"] if (self.camera_ok and not face_gone) else None
        self._show_face("cam", self._boost(cam or self._rest(), self.st["tracked_boost"],
                                           self.st["tracked_brow_boost"]))
        self._show_camera_use(silent)
        self._blink_recording()
        try:
            self._show_preview(snap.get("cam_frame"))
        except Exception as e:   # the picture is extra; never let it stop the faces
            log(f"camera picture: {e}")
            self.preview = None
        self._menu_autoclose()
        self._scroll_script()
        self._show_feeling("voice", shown_emotion)
        face_here = self.camera_ok and now - self._face_seen < 1.5
        self._show_feeling("cam", snap.get("face_va") if face_here else None)
        self._draw_flow(silent, snap["level"], face_here)
        self._draw_dots(shown_emotion)
        lvl = min(1.0, snap["level"] * 12)
        w = int(460 * lvl)
        if w != getattr(self, "_level_w", None):
            self._level_w = w
            if not self.level.find_withtag("bar"):
                self.level.create_rectangle(0, 0, 0, 8, fill=ACCENT, outline="", tags="bar")
            self.level.coords("bar", 0, 0, w, 8)
        if self.mode == "listen" and self.last_taught and \
                time.time() - self.last_touch > float(self.st["idle_reset_seconds"]):
            self.last_taught = 0        # back to the plain start text for the next visitor
            self._clear_choice()
            self._reset_views()
            self._show_texts()

    def _show_face(self, key, values):
        if not self.st["show_head_movement"]:
            values = {n: v for n, v in values.items() if n not in HEAD_NAMES}
        shown = self._shown[key]
        new = {n: shown.get(n, v) + (v - shown.get(n, v)) * 0.5 for n, v in values.items()}
        self._shown[key] = new
        last = self._last_drawn[key]
        if not last or any(abs(v - last.get(n, -1.0)) > 0.003 for n, v in new.items()):
            self._last_drawn[key] = dict(new)
            self.faces[key].show(new)

    def _lipsync(self, values, level):
        """Live lip-sync layer (Rhubarb needs a whole recording, so live the mouth follows the voice's loudness
        instead): opens the jaw and lips with the sound, mixed in at the Lip-sync slider's strength."""
        s = float(self.st["lipsync"])
        target = min(1.0, max(0.0, (level - 0.004) * float(self.st["lipsync_gain"])))
        self._mouth += (target - self._mouth) * (0.6 if target > self._mouth else 0.3)
        if s <= 0:
            return values
        m = self._mouth
        out = dict(values)
        for name, amount in (("jawOpen", 0.75), ("mouthLowerDownLeft", 0.45), ("mouthLowerDownRight", 0.45),
                             ("mouthUpperUpLeft", 0.2), ("mouthUpperUpRight", 0.2), ("mouthClose", 0.0)):
            if name in out:
                out[name] = out[name] * (1 - s) + amount * m * s
        return out

    def _rest(self):
        names = self.model.face_names if self.model else []
        return {n: (0.5 if n in HEAD_NAMES else 0.0) for n in names}

    @staticmethod
    def _boost(values, boost, brow_boost):
        bb, b = float(brow_boost), float(boost)
        out = {}
        for n, v in values.items():
            if n in HEAD_NAMES:
                out[n] = v
                continue
            if n.startswith("brow"):
                v = min(1.0, v * bb)
            out[n] = min(1.0, v * b)
        return out

    # ================================================================== recording while teaching
    def _rec_dir(self):
        d = Path(self.st["recordings_dir"]) if self.st["recordings_dir"] else HERE / "recordings"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _start_recording(self):
        self.rec_paths = None
        if not (self.st["record_with_consent"] and self.camera_ok and self.session):
            return
        base = self._rec_dir() / time.strftime("visitor_%Y%m%d_%H%M%S")
        self.rec_paths = {"base": base, "video": base.with_suffix(".mp4"), "wav": base.with_suffix(".wav"),
                          "json": base.with_suffix(".json")}
        try:
            self.writer = FrameWriter(self.session, self.rec_paths["video"])
            self.rec_label.configure(text="● Recording your face and voice")
        except Exception as e:
            log(f"could not start recording: {e}")
            self.writer = None

    def _stop_recording(self, keep=True):
        w, self.writer = self.writer, None
        self.rec_label.configure(text="")
        if w is None:
            return
        w.stop()
        if not keep or not self.rec_paths:
            return
        try:
            import soundfile as sf
            audio = np.concatenate(self.tap.chunks) if self.tap.chunks else np.zeros(0, np.float32)
            sf.write(str(self.rec_paths["wav"]), audio, SAMPLE_RATE, subtype="PCM_16")
            self._note_recording(recorded=time.strftime("%Y-%m-%d %H:%M:%S"), consent="on-screen notice",
                                 video_error=w.error)
            log(f"recorded {self.rec_paths['base'].name} ({len(audio) / SAMPLE_RATE:.1f} s)")
        except Exception as e:
            log(f"could not save the recording: {e}")

    def _note_recording(self, **info):
        if not self.rec_paths:
            return
        p = self.rec_paths["json"]
        try:
            data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            data.update({k: v for k, v in info.items() if v is not None})
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as e:
            log(f"could not write {p.name}: {e}")

    # ================================================================== counts
    def _count(self):
        n = self.face.takes if self.face else 0
        if n == 0:
            self.count_var.set("Not taught yet")
            return
        secs = int(round(self.face.seconds))
        if secs < 60:
            t = f"{secs} s"
        elif secs < 3600:
            t = f"{secs // 60} min {secs % 60} s"
        else:
            t = f"{secs // 3600} h {secs % 3600 // 60} min"
        self.count_var.set(f"Taught in {n} take{'s' if n != 1 else ''}  \u00b7  {t} of teaching")

    def _forget(self):
        if self.face and messagebox.askyesno("Clear learning",
                                             f"Clear everything the face learned in {self.face.takes} takes? "
                                             f"The face goes back to blank.", parent=self):
            self.face.forget()
            self.emotion.forget()
            self.last_taught = 0
            self._count()
            self._show_texts()

    # ================================================================== the feelings map
    def _pad_geom(self):
        return 95, 45, 270   # left, top, size of the square (room around it for the names)

    def _to_pad(self, v, a):
        x0, y0, s = self._pad_geom()
        return x0 + (v + 1) / 2 * s, y0 + (1 - (a + 1) / 2) * s

    def _from_pad(self, x, y):
        x0, y0, s = self._pad_geom()
        v = max(-1.0, min(1.0, (x - x0) / s * 2 - 1))
        a = max(-1.0, min(1.0, 1 - (y - y0) / s * 2))
        return v, a

    def _draw_pad(self):
        """The square, coloured by feeling (the colours fade to white in the neutral middle), with the 12 names
        outside it in their colours, placed as in the main panel: evenly spaced around the square, a third of a
        side apart, the corners included."""
        from PIL import Image, ImageTk
        c = self.pad
        x0, y0, size = self._pad_geom()
        x1, y1 = x0 + size, y0 + size
        g = np.linspace(-1, 1, size)
        V, A = np.meshgrid(g, -g)
        rgb, r = _ring_rgb(V, A)
        tint = 0.6 * r
        img = (255 * (1 - tint) + rgb * tint).clip(0, 255).astype(np.uint8)
        self._pad_img = ImageTk.PhotoImage(Image.fromarray(img))
        c.create_image(x0, y0, image=self._pad_img, anchor="nw")
        c.create_rectangle(x0, y0, x1, y1, outline="#c9ccd4", width=2)
        c.create_line(x0 + size / 2, y0, x0 + size / 2, y1, fill="#ffffff")
        c.create_line(x0, y0 + size / 2, x1, y0 + size / 2, fill="#ffffff")
        gap = 5
        f1, f2 = size / 3, 2 * size / 3
        places = [
            (x1 + gap, y1 - f2, "w"), (x1 + gap, y0 - gap, "sw"), (x0 + f2, y0 - gap, "s"), (x0 + f1, y0 - gap, "s"),
            (x0 - gap, y0 - gap, "se"), (x0 - gap, y0 + f1, "e"), (x0 - gap, y0 + f2, "e"), (x0 - gap, y1 + gap, "ne"),
            (x0 + f1, y1 + gap, "n"), (x0 + f2, y1 + gap, "n"), (x1 + gap, y1 + gap, "nw"), (x1 + gap, y1 - f1, "w")]
        for (name, _deg), (tx, ty, anchor) in zip(EMOTION_RING, places):
            c.create_text(tx, ty, text=name, anchor=anchor, fill=_darker(EMOTION_COLOURS[name]),
                          font=("Helvetica", 14, "bold"))

    def _draw_dots(self, emotion):
        """The two dots are made once and then only moved or recoloured when they change."""
        c = self.pad
        if not hasattr(self, "_dot_ids"):
            self._dot_ids = (c.create_oval(0, 0, 0, 0, fill=GUESS, outline="white", width=3, state="hidden"),
                             c.create_oval(0, 0, 0, 0, fill=TEXT, outline="white", width=3, state="hidden"))
            self._dots_shown = None
        guess = None
        if emotion is not None and self.choice is None:
            x, y = self._to_pad(*emotion)
            guess = (int(x), int(y), emotion_colour(*emotion))
        yours = None
        if self.choice is not None:
            x, y = self._to_pad(*self.choice)
            yours = (int(x), int(y))
        if (guess, yours) == self._dots_shown:
            return
        self._dots_shown = (guess, yours)
        gid, yid = self._dot_ids
        if guess:
            c.coords(gid, guess[0] - 13, guess[1] - 13, guess[0] + 13, guess[1] + 13)
            c.itemconfigure(gid, fill=guess[2], state="normal")
        else:
            c.itemconfigure(gid, state="hidden")
        if yours:
            c.coords(yid, yours[0] - 15, yours[1] - 15, yours[0] + 15, yours[1] + 15)
            c.itemconfigure(yid, state="normal")
            c.tag_raise(yid)
        else:
            c.itemconfigure(yid, state="hidden")

    def _show_feeling(self, key, emotion):
        """A face's outline and the name above it take the colour of the feeling it reads (None = grey)."""
        if emotion is None:
            name, col = "", "#b8b8c0"
        else:
            name, col = emotion_name(*emotion), emotion_colour(*emotion)
        if self._feel_shown.get(key) == (name, col):
            return
        self._feel_shown[key] = (name, col)
        frame, lab = self.feel_widgets[key]
        frame.configure(bg=col)
        lab.configure(text=name, fg=_darker(col) if name != "neutral" else DIM)

    # ================================================================== what is happening (flow chart)
    def _draw_flow(self, silent, level, face_here):
        """Voice -> feeling -> face model -> the voice face, lit while sound comes in; the camera's dashed
        arrows into both models light up red only while teaching; the feeling box shows the feeling's colour."""
        # lit while sound comes in, and for half a second after (so it doesn't flicker between words)
        hearing = not silent and time.perf_counter() - self._sound_seen < 0.5
        teach = self.mode == "teach" and self.camera_ok
        feel = self._feel_shown.get("voice", ("", "#b8b8c0"))
        state = (hearing, teach, self.choice is not None, face_here, feel)
        if state == self._flow_state:
            return
        self._flow_state = state
        c = self.flow
        c.delete("all")
        on, off = ACCENT, "#c9ccd4"
        f = ("Helvetica", 11, "bold")

        def box(x0, y0, x1, y1, text, lit, fill=PANEL, colour=None):
            colour = colour or (on if lit else off)
            c.create_rectangle(x0, y0, x1, y1, fill=fill, outline=colour, width=3 if lit else 2)
            c.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=text, font=f, fill=TEXT if lit else DIM,
                          justify="center", width=x1 - x0 - 8)

        def arrow(x0, y0, x1, y1, lit, colour=None, dash=None):
            c.create_line(x0, y0, x1, y1, fill=colour or (on if lit else off), width=3 if lit else 2,
                          arrow="last", arrowshape=(10, 12, 4), dash=dash)

        L0, L1, X = 4, 156, 80     # the main chain, left column (X = its middle)
        box(L0, 4, L1, 54, "Your voice\n(microphone)", hearing)
        arrow(X, 54, X, 84, hearing)
        tint = "#ffffff" if not feel[0] else self._tint(feel[1])
        box(L0, 84, L1, 134, "Feeling\n" + ("(your dot)" if self.choice is not None else "(from your voice)"),
            hearing or self.choice is not None, fill=tint)
        arrow(X, 134, X, 164, hearing)
        box(L0, 164, L1, 206, "Face model", hearing)
        arrow(X, 206, X, 236, hearing)
        box(L0, 236, L1, 290, "The face from\nyour voice", hearing)
        # the camera: teaches both models, only while teaching
        cam_col = RED if teach else (GREEN if face_here else off)
        box(194, 4, 286, 54, "Camera", teach or face_here, colour=cam_col)
        dash = None if teach else (4, 4)
        tcol = RED if teach else off
        c.create_line(240, 54, 240, 185, fill=tcol, width=3 if teach else 2, dash=dash)
        arrow(240, 109, L1 + 2, 109, teach, colour=tcol, dash=dash)
        arrow(240, 185, L1 + 2, 185, teach, colour=tcol, dash=dash)
        c.create_text(198, 147, text="teaches\n(while\nenabled)", font=("Helvetica", 10),
                      fill=RED if teach else DIM, justify="center")

    @staticmethod
    def _muted(hex_colour, k=0.5):
        """A colour mixed half-and-half with dark grey: calm, and easy to read on white."""
        r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(int(x * k + d * (1 - k)) for x, d in zip((r, g, b), (74, 74, 80)))

    @staticmethod
    def _tint(hex_colour, k=0.35):
        r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
        return "#%02x%02x%02x" % tuple(int(255 * (1 - k) + x * k) for x in (r, g, b))

    # ================================================================== the text to read aloud
    def _load_script(self):
        if self.st["script_path"]:
            p = Path(self.st["script_path"])
        else:   # default prompt in prompts/ (with fallback to legacy root filenames)
            candidates = (
                "prompts/script_03_exhibition.txt",
                "prompts/script_02_varied.txt",
                "prompts/script_01_classic.txt",
                "scripttoread3.txt",
                "scripttoread2.txt",
                "scripttoread.txt",
            )
            p = HERE.parent / candidates[0]
            for name in candidates:
                cand = HERE.parent / name
                if cand.exists():
                    p = cand
                    break
        try:
            return p.read_text(encoding="utf-8").strip()
        except OSError as e:
            log(f"could not read the script {p}: {e}")
            return ""

    def _layout_script(self):
        """Wraps the text into lines once and makes one small text item per line (moving one big item every
        frame made the whole app slow). Each section is coloured (muted) by its feeling, from its subtitle line,
        e.g. "2. Happy / joyful: ..." -> happy, "3. Sad / despairing: ..." -> sad. The subtitles are not scrolled:
        the current one is pinned above the text (see _scroll_script)."""
        import re
        import tkinter.font as tkfont
        font = tkfont.Font(family="Helvetica", size=21)
        families = {_YELLOW: ("happy", "joyful", "joy", "excited", "pleased", "glad", "cheerful"),
                    _RED: ("angry", "raging", "rage", "annoyed", "annoying", "nervous", "afraid", "fearful"),
                    _BLUE: ("sad", "despairing", "despair", "bored", "sleepy", "gloomy", "tired"),
                    _GREEN: ("calm", "relaxed", "peaceful", "content", "serene")}
        word_colour = {w: self._muted(col) for col, ws in families.items() for w in ws}
        width, lines = 980, []          # (text, section index)
        self._sections = [("", TEXT)]   # (subtitle, colour); 0 = text before any subtitle
        after_head = False
        for para in self.script_text.splitlines():
            heading = re.match(r"\s*\d+[.)]\s*([A-Za-z]+)", para)
            if heading:
                self._sections.append((para.strip(), word_colour.get(heading.group(1).lower(), TEXT)))
                after_head = True
                continue
            sec = len(self._sections) - 1
            words, line = para.split(), ""
            if not words:
                if not after_head:          # no blank line straight under a subtitle
                    lines.append(("", sec))
                continue
            after_head = False
            for w in words:
                trial = f"{line} {w}".strip()
                if font.measure(trial) <= width or not line:
                    line = trial
                else:
                    lines.append((line, sec))
                    line = w
            lines.append((line, sec))
        self._line_h = font.metrics("linespace") + 4
        self._line_section = [sec for _t, sec in lines]
        self._section_shown = None
        c = self.scroll_c
        for i, (line, sec) in enumerate(lines):
            c.create_text(0, 8 + i * self._line_h, text=line, anchor="nw", fill=self._sections[sec][1], font=font,
                          tags="script")
        self._script_font = font
        self._script_lines = lines
        self._script_total = len(lines) * self._line_h + 8
        self._script_h = int(c.cget("height"))
        # the text stays put; scrolling moves the canvas's view over it (one cheap step, no item updates)
        c.configure(scrollregion=(0, -self._script_h, 4000, self._script_total + self._script_h),
                    yscrollincrement=1)
        self._script_off = 0.0     # how far it has scrolled (pixels)
        self._script_drawn = None  # the view position last shown

    def _note_face(self, cam_values):
        """Notes when someone is in front of the camera: their tracked face is still changing."""
        if cam_values:
            sig = round(sum(cam_values.values()), 4)
            if sig != self._cam_sig:
                self._cam_sig = sig
                self._face_seen = time.perf_counter()

    def _scroll_script(self):
        """Scrolls the text up slowly, all the time, and starts again from the top after the end."""
        now = time.perf_counter()
        if not self.script_text:
            return
        if self._script_lines is None:
            self._layout_script()
        active = True               # the text always scrolls
        self._script_active = active
        c = self.scroll_c
        dt = min(0.2, now - getattr(self, "_script_t", now))
        self._script_t = now
        if not active:
            return
        self._script_off += float(self.st["script_speed"]) * dt
        if self._script_off > self._script_total:            # past the end: start again from the bottom
            self._script_off = -float(self._script_h)
        step = int(self._script_off)
        if step != self._script_drawn:                       # only when it has moved a whole pixel
            self._script_drawn = step
            c.yview_moveto((step + self._script_h) / (self._script_total + 2 * self._script_h))
            # the subtitle of the section at the top of the text area, pinned above it
            i = max(0, min(len(self._line_section) - 1, int((step + self._line_h / 2) // self._line_h)))
            sec = self._line_section[i] if self._line_section else 0
            if sec != self._section_shown:
                self._section_shown = sec
                title, col = self._sections[sec]
                self.script_head.configure(text=title, fg=col if col != TEXT else DIM)

    # ================================================================== quit
    def _launch_and_quit(self, script):
        """Starts another exhibition script in its own window, then closes this one (so only one uses the camera,
        microphone and processor at a time). If closing gets stuck, this process ends itself after 4 s anyway."""
        import subprocess
        try:
            subprocess.Popen([sys.executable, str(script)], cwd=str(HERE.parent),
                             creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        except Exception as e:
            log(f"could not start {script}: {e}")
            messagebox.showerror("Could not switch", f"Could not start {Path(script).name}:\n{e}", parent=self)
            return
        log(f"switching to {Path(script).name}")
        threading.Timer(4.0, lambda: os._exit(0)).start()
        self._quit()

    def _switch_to_demo(self):
        self._launch_and_quit(HERE / "test_with_videos.py")

    def _quit(self):
        try:
            self._stop_recording()
        except Exception:
            pass
        try:
            if self.session:
                self.session.stop()
        except Exception:
            pass
        for fv in getattr(self, "faces", {}).values():
            try:
                fv.release()
            except Exception:
                pass
        self.destroy()


def main():
    Exhibit().mainloop()


if __name__ == "__main__":
    main()
