"""
Enrollment panel - working version (not a mockup).

The normal way to open a take is the in-app "Open project..." button (or
--project on the CLI), which reads a single "<take>.faceanim" manifest -
written automatically by run_enrollment_take() for every recording - that
already knows about every sibling file for that take (video, audio, every
automatic pass's CSV, and any corrections previously saved from the panel).
See facepipeline/io.py's save_project_file/load_project_file.

The individual --video/--audio/--emotion-csv/... flags below still work
too (e.g. for a take from before this existed, or scripting), and "Load
existing take..." still browses by video + naming convention:
  --video   path to the recorded .mp4
  --audio   path to the recorded .wav
  --emotion-csv   the *_emotion_curve.csv from analyze_windows() (optional) -
                   the voice-emotion guess. It seeds the separate, editable
                   "final" curve the practitioner actually corrects by hand
                   (a 4th marker on the circumplex, alongside the read-only
                   voice/text/face guesses) - until the trust model exists to
                   blend all three guesses automatically.
  --facs-csv      a generic "time,AU1,AU4,AU12,..." CSV from your FACS
                   extractor (optional - format assumed, adjust the parser
                   in facepipeline/io.py if yours differs)
  --text-emotion-csv / --face-emotion-csv   read-only reference guesses
                   (facepipeline/emotion/text_emotion.py, face_emotion.py) -
                   shown as extra markers alongside the editable curve, not
                   edited themselves.
  --out     fallback directory for saved edits when no video/take is loaded
            at all (default: ./edits) - normally edits save next to the
            take itself instead, see save_edits().

If a file isn't given, that track is simply left empty (with a clear
"no data" label) rather than filled with synthetic placeholder data, so
what you see always reflects what's actually loaded.

Install:
    pip install opencv-python-headless pillow soundfile numpy sounddevice

Run (via the thin wrapper):
    python scripts/run_enrollment_panel.py --project recordings/test_001.faceanim
"""

import argparse
import copy
import math
import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageTk

try:
    import sounddevice as sd
    HAVE_SD = True
except Exception:
    HAVE_SD = False

from ..capture.enrollment_session import reprocess_take, run_enrollment_take
from ..capture.unity_sender import UnitySender, au_to_arkit
from ..facial_au.blendshape_extraction import first_frame_blendshapes
from ..lipsync import rhubarb
from ..config import HEAD_NAMES, HEAD_RANGE_DEG, load_settings, save_settings
from ..emotion import text_emotion
from ..speech_to_text.whisper_transcribe import transcribe_or_align
from ..io import (
    compute_waveform_bins,
    load_emotion_csv,
    load_facs_csv,
    load_keyframes_json,
    load_project_file,
    load_transcript_json,
    load_va_curve_csv,
    save_facs_csv,
    save_keyframes_json,
    save_project_file,
    save_transcript_json,
    save_va_curve_csv,
)
from .face_view import FaceViewPane
from .record_dialog import RecordDialog, unique_take_name
from .settings_dialog import SettingsDialog
from .theme import (
    AUDIO_C,
    BG,
    EMOTION_C,
    FACE_EMO_C,
    FACS_EMO_C,
    FACS_C,
    EDITED_C,
    LANE_X,
    LANE_W,
    LINE,
    PANEL,
    PANEL2,
    PLAYHEAD_C,
    TEXT,
    TEXT_DIM,
    TEXT_EMO_C,
    TEXT_FAINT,
    TRACK_H,
    VOICE_EMO_C,
    MODEL_EMO_C,
    GUESS_DIM_C,
    quad_color,
)

# The timeline's FACS row is only dots now (no curve): one per keyframe / model window, orange where a FACS value was edited.
SHOW_FACS_TRACK = True
# Rhubarb strength: one value for the whole take. (The per-keyframe code is kept; set this True to use it again.)
RHUBARB_PER_KEYFRAME = False
PLAY_SPEED_MIN, PLAY_SPEED_MAX, PLAY_SPEED_STEP = 0.25, 2.0, 0.05  # the playback speed slider (5% steps)
NUDGE_STEP = 0.05  # one click of an emotion nudge button, on the -1..1 scale

# Pipeline graph (what the app is using right now): node -> (label, column, row, kind), and the lines between them.
PIPE_W, PIPE_H = 340, 216
PIPE_NODES = {
    "video": ("Video", 0, 0.0, "source"), "audio": ("Audio", 0, 3.0, "source"),
    "tracker": ("Face tracker", 1, 0.0, "analysis"), "face_emo": ("Face emotion", 1, 1.0, "analysis"),
    "voice_feat": ("Voice features", 1, 2.0, "analysis"), "voice_emo": ("Voice emotion", 1, 3.0, "analysis"),
    "text_emo": ("Text emotion", 1, 4.0, "analysis"), "rhubarb": ("Rhubarb", 1, 5.0, "output"),
    "face_model": ("Face model", 2, 1.5, "model"), "emo_model": ("Emotion model", 2, 3.0, "model"),
    "face_edits": ("Face edits", 3, 0.3, "edit"), "post": ("Post process", 3, 1.5, "output"),
    "unity": ("Output", 3, 2.7, "output"),
    "emo_edits": ("Emotion edits", 2, 4.3, "edit"),
}
PIPE_SMALL = {"post", "rhubarb", "unity"}  # drawn as a smaller box
PIPE_KIND_C = {"source": "#4a6fa5", "analysis": "#1f8f7e", "model": "#e0189a", "edit": "#ff7a00", "output": "#7a5cc2"}
# The Emotion row is taller than the others: the final emotion on top, then one thin lane per guess.
EMO_LANE_PX = 10  # height of each thin guess lane (voice/text/model/face) inside the Emotion row
N_EMO_LANES = 5   # voice, text, model, face, facs
EMO_H = TRACK_H + N_EMO_LANES * EMO_LANE_PX
AUDIO_H = max(24, int(0.6 * TRACK_H))  # the Audio row is smaller, to make room for the Difference row
DIFF_ROW = 3 if SHOW_FACS_TRACK else 2  # how far the output is from the video / the guesses
UNF_ROW = DIFF_ROW + 1                   # last row: how unfamiliar each moment is to the (GP) models
ROW_NAMES = ["Audio", "Emotion"] + (["FACS"] if SHOW_FACS_TRACK else []) + ["Difference", "Unfamiliar"]
DIFF_UNF_EMO_C, DIFF_UNF_FACE_C = MODEL_EMO_C, "#00a5b5"  # Unfamiliar row (GP models): emotion model pink, face cyan
DIFF_UNF_TOP = 0.5  # unfamiliarity runs 0..1, but in practice stays well below 0.5
DIFF_FACS_C = "#3d4250"  # face-values difference line: dark grey (the guess colours are taken by the emotion lines)
DIFF_FACS_TOP, DIFF_EMO_TOP = 0.2, 1.0   # value at the top of the Difference row (higher values are clipped)
EMO_LANES = (("voice", "voice_keyframes", VOICE_EMO_C, "voice_pt"), ("text", "text_keyframes", TEXT_EMO_C, "txt_pt"),
             ("model", "model_keyframes", MODEL_EMO_C, "model_pt"), ("face", "face_keyframes", FACE_EMO_C, "face_pt"),
             ("facs", "facs_keyframes", FACS_EMO_C, "facs_pt"))
TIMELINE_H = 26 + AUDIO_H + EMO_H + TRACK_H * (len(ROW_NAMES) - 2) + 10 * (len(ROW_NAMES) - 1) + 14


# Named emotions on the valence/arousal plane, for the final emotion's name. The name is always worked out
# from the point's current position (nearest of these), so it stays right after edits.
# Twelve emotions around the valence/arousal circle, three per quadrant at 15/45/75 degrees within it (the
# common circumplex layout, after Russell 1980), at 0.8 of the way out; neutral in the centre.
_EMOTION_RING = (("pleased", 15), ("happy", 45), ("excited", 75), ("annoying", 105), ("angry", 135),
                 ("nervous", 165), ("sad", 195), ("bored", 225), ("sleepy", 255), ("calm", 285),
                 ("peaceful", 315), ("relaxed", 345))
EMOTION_NAMES = {"neutral": (0.0, 0.0)}
EMOTION_NAMES.update({n: (round(0.8 * np.cos(np.radians(d)), 3), round(0.8 * np.sin(np.radians(d)), 3))
                      for n, d in _EMOTION_RING})


def _emotion_name(v, a):
    return min(EMOTION_NAMES, key=lambda n: (EMOTION_NAMES[n][0] - v) ** 2 + (EMOTION_NAMES[n][1] - a) ** 2)


def _nearest_kf(keyframes, t):
    """The keyframe closest in time to t (the earlier one on a tie). None if the list is empty.
    (It used to be "the last keyframe at or before t", so with keyframes every 0.25 s the one being
    shown/edited could sit up to 0.25 s behind the playhead - on the wrong diamond.)"""
    idx = _nearest_kf_index(keyframes, t)
    return None if idx is None else keyframes[idx]


def _nearest_kf_index(keyframes, t):
    """Same selection rule as _nearest_kf but returns the index instead of the dict, so the caller
    can track/compare "which keyframe" rather than just its values. None if the list is empty."""
    if not keyframes:
        return None
    return min(range(len(keyframes)), key=lambda i: (abs(keyframes[i]["t"] - t), keyframes[i]["t"]))


def _interp_kf(keyframes, t):
    """
    Linearly interpolates v/a between the two keyframes bracketing t (by
    their "t" timestamp), instead of snapping to the nearest sample like
    _nearest_kf does - so a reference guess's dot moves smoothly as the
    playhead moves between two window samples rather than jumping in steps.
    label/confidence aren't numeric, so they're carried over from whichever
    side of the interpolation is closer in time.

    Falls back to the nearest endpoint before the first sample, after the
    last one, or when there's only one sample. Returns a plain dict (never
    a shared reference into `keyframes`), or None if the list is empty.
    """
    if not keyframes:
        return None
    if len(keyframes) == 1 or t <= keyframes[0]["t"]:
        return dict(keyframes[0])
    if t >= keyframes[-1]["t"]:
        return dict(keyframes[-1])
    for k0, k1 in zip(keyframes, keyframes[1:]):
        if k0["t"] <= t <= k1["t"]:
            span = k1["t"] - k0["t"]
            frac = (t - k0["t"]) / span if span > 0 else 0.0
            near = k0 if frac < 0.5 else k1
            return {
                "t": t,
                "v": k0["v"] + (k1["v"] - k0["v"]) * frac,
                "a": k0["a"] + (k1["a"] - k0["a"]) * frac,
                "label": near.get("label", ""),
                "confidence": k0.get("confidence", 1.0) + (k1.get("confidence", 1.0) - k0.get("confidence", 1.0)) * frac,
            }
    return dict(keyframes[-1])  # unreachable in practice, kept as a safe fallback


def _active_span_kf(keyframes, t):
    """
    Step-function lookup for keyframes that carry a real "active for this
    long" span (start_s/end_s) - namely text_emotion.analyze_words()'s
    per-word rows, where a word's guess is meant to hold steady for its
    whole span (word duration + trailing pause until the next word) rather
    than glide toward the next word's very different guess the way
    _interp_kf's linear blend would.

    Returns the keyframe whose [start_s, end_s) contains t, else the
    nearest keyframe in time (previous one if t is past the last span,
    next one if t is before the first), else None if the list is empty.
    Falls back to _interp_kf for keyframes with no start_s/end_s (e.g. the
    editable "final" curve), so this is safe to call generically.
    """
    if not keyframes:
        return None
    if "start_s" not in keyframes[0]:
        return _interp_kf(keyframes, t)
    for k in keyframes:
        if k["start_s"] <= t < k["end_s"]:
            return dict(k)
    before = [k for k in keyframes if k["end_s"] <= t]
    if before:
        return dict(before[-1])
    return dict(keyframes[0])


def _keyframes_from_va_rows(rows):
    """
    Converts text_emotion.analyze_words()/save_va_curve_csv()-shaped rows
    ({"start_s","end_s","v","a","label","confidence"}) straight into the
    panel's keyframe shape, the same way io.load_va_curve_csv() does when
    reading them back from a file - used when re-deriving text_keyframes
    in-memory right after re-alignment, without a round trip through disk.
    """
    return [{
        "t": (r["start_s"] + r["end_s"]) / 2,
        "v": r["v"], "a": r["a"],
        "label": r.get("label") or "",
        "confidence": r.get("confidence", 1.0),
        "start_s": r["start_s"], "end_s": r["end_s"],
    } for r in rows]


# Human-friendly ruler-tick spacings (seconds) that _draw_ruler() rounds up
# to, so tick labels stay readable at any zoom level instead of either
# crowding together or leaving huge unlabeled gaps.
_NICE_TIME_STEPS = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200]


def _nice_time_step(raw_seconds):
    """Rounds a raw tick spacing (in seconds) up to the nearest value in
    _NICE_TIME_STEPS, so the ruler never ends up with an odd 7.3s spacing."""
    if raw_seconds <= 0:
        return _NICE_TIME_STEPS[0]
    for step in _NICE_TIME_STEPS:
        if step >= raw_seconds:
            return step
    return _NICE_TIME_STEPS[-1]


# Timeline zoom bounds/step - 1.0x reproduces the original fixed-width layout
# exactly (LANE_W pixels for the whole clip), so "Fit" is just _set_zoom(1.0).
MIN_ZOOM = 0.2   # absolute floor/ceiling; the real limits follow the take (see _zoom_limits)
MAX_ZOOM = 2000.0
ZOOM_STEP = 1.5
MAX_PX_PER_S = 400  # zooming in stops at 400 pixels per second (a 0.25 s keyframe step = 100 px)


# ---------------------------------------------------------------- main app
class EnrollmentPanel(tk.Tk):
    _raw_load = False      # True after "Load existing take": media only, no analysis files read
    _project_file = None   # the .faceanim this take came from (Save edits suggests its name)
    _fresh_voice = None    # voice analysis made fresh from the audio for Model face (see _start_fresh_voice)
    _fresh_busy = False
    _rest_base = None      # resting-face blendshapes (first frame of the loaded video), see _zero_rest
    _rest_key = None
    _rest_busy = False
    _rest_failed = None
    sel = None             # selected time range (t0, t1) on the timeline, for mass emotion edits
    _sel_anchor = None
    _sel_moved = False
    _pipe_state = None
    rhubarb_strength = rhubarb.DEFAULT_STRENGTH
    _rhubarb_flag = False
    boost = 1.0
    brow_boost = 2.0
    _boost_updating = False
    _pred_orig = None      # the model's untouched prediction, to tell edited points from predicted ones

    def __init__(self, args):
        super().__init__()
        self.title("Enrollment panel")
        self._live = None  # a running live session (see "Go live")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.configure(bg=BG)
        self.geometry("1790x815")
        self._fill_screen()
        self.args = args
        self.playing = False
        self.audio_thread = None

        if getattr(args, "project", None):
            self._apply_project_manifest(load_project_file(args.project))
            self._project_file = args.project
        else:
            self._load_video(args.video)
            self._load_audio(args.audio)
            self._load_voice_emotion(args.emotion_csv)
            self._load_facs(self._face_csv(getattr(args, "blendshapes_csv", None), args.facs_csv))
            self._load_text_emotion(getattr(args, "text_emotion_csv", None))
            self._load_face_emotion(getattr(args, "face_emotion_csv", None))
            self._seed_final_keyframes()  # after the face guess is loaded: the start curve averages voice and face
            self._load_transcript(getattr(args, "transcript_json", None))

        self.cur = 0.0
        self.selected_kf = 0  # index into self.keyframes currently shown/edited on the circumplex
        self.zoom = 1.0  # timeline zoom multiplier - 1.0 = original fixed-width layout
        # True while the pointer is over a text-emotion guess dot (pad/timeline/legend) - see
        # _on_guess_hover()/_update_playhead(): suppresses the playhead-driven transcript
        # highlight so a deliberate hover isn't immediately clobbered by "now"'s word.
        self._hovering_text = False

        # StringVars built before _build_layout so the labels there can bind to them;
        # _update_info_labels() (which also fills the transcript Text widget) runs after
        # _build_layout() since that's what actually creates transcript_text.
        self.header_var = tk.StringVar()
        self.status_var = tk.StringVar(value="")
        self.transcript_status_var = tk.StringVar()
        self.zoom_var = tk.StringVar(value="1.0x")

        # Window/hop moved here from the Settings dialog (see settings_dialog.py's
        # docstring) - initialized from settings.json, persisted back to it via
        # _apply_window_hop() whenever edited, so record/re-run (which always
        # load_settings() fresh) pick up whatever was last set from either place.
        initial_settings = load_settings()
        self.window_var = tk.StringVar(value=str(initial_settings["window_seconds"]))
        self.hop_var = tk.StringVar(value=str(initial_settings["hop_seconds"]))

        self._build_layout()
        self._restore_ticks()
        self._update_info_labels()
        self._draw_timeline()
        self._auto_fit()
        self._update_circumplex()
        self._render_video_at(0.0)
        self._update_playhead()

    # -------------------------------------------------------------- loading
    def _load_video(self, path):
        if path and os.path.exists(path):
            self.cap = cv2.VideoCapture(path)
            self._last_frame_idx = -1
            self._cap_next = 0          # the frame the main reader would read next
            self._video_path = path
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 24
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.duration = self.frame_count / self.fps if self.fps else 10.0
            self.has_video = True
        else:
            print(f"[warn] no video at {path!r} - showing placeholder frame")
            self.cap = None
            self._video_path = None
            self.fps = 24
            self.duration = 16.0
            self.has_video = False

    def _load_audio(self, path):
        if path and os.path.exists(path):
            samples, sr = sf.read(path)
            self.audio_samples, self.audio_sr = samples, sr
            self.duration = max(self.duration, len(samples) / sr) if self.has_video else len(samples) / sr
            self.wave_bins = compute_waveform_bins(samples, sr, 130)
            self.has_audio = True
        else:
            print(f"[warn] no audio at {path!r} - audio track left empty")
            self.audio_samples, self.audio_sr = None, None
            self.wave_bins = []
            self.has_audio = False

    def _load_voice_emotion(self, path):
        """Voice-emotion guess (SpeechBrain SER) - a read-only reference marker,
        the same as text/face. See facepipeline.emotion.speech_emotion.
        Call _seed_final_keyframes() afterward unless a saved edited curve is
        about to be loaded into self.keyframes instead (see _apply_project_manifest)."""
        if path and os.path.exists(path):
            self.voice_keyframes = load_emotion_csv(path)
            self.has_voice_emotion = True
        else:
            print(f"[warn] no emotion CSV at {path!r} - voice-emotion reference left empty")
            self.voice_keyframes = []
            self.has_voice_emotion = False
        self._load_model_emotion()

    def _model_enabled(self):
        v = getattr(self, "use_model_var", None)
        return True if v is None else bool(v.get())

    def _on_use_model_toggle(self):
        """Off: no model guess and no Model face (the emotion curve you are editing is left as it is).
        On: the model's guess comes back."""
        if not self._model_enabled() and getattr(self, "model_face_var", None) is not None:
            self.model_face_var.set(False)
        self._load_model_emotion()
        self._update_model_info()
        self.status_var.set("Model on." if self._model_enabled() else "Model off.")
        self._after_model_mode_change()

    def _load_model_emotion(self, force_reload=False):
        """Audio-only emotion guess from the trained personalized emotion KNN (models/personalized_knn.joblib).
        Empty if no model is trained yet. Shown as the "model" guess, and used to seed the final curve.
        If "Model face" is ticked, its face prediction is redone for this take too - and the tick is
        removed (with a message) when that can't be done, so the panel never claims a model face it
        isn't showing."""
        self.model_keyframes = []
        self.pred_face = None
        path = self._model_file()
        af = getattr(self.args, "audio_features_csv", None)
        if self._model_enabled() and os.path.exists(path) and af and os.path.exists(af) and self.voice_keyframes:
            try:
                mtime = os.path.getmtime(path)
                if force_reload or getattr(self, "_knn_model_mtime", None) != mtime:
                    from ..models.personalized_knn import PersonalizedKNN
                    self._knn_model = PersonalizedKNN.load(path)
                    self._knn_model_mtime = mtime
                from ..models.personalized_knn import emotion_keyframes_for_audio
                self.model_keyframes = emotion_keyframes_for_audio(self._knn_model, af, self.voice_keyframes,
                                                                   self.text_keyframes)
            except Exception as e:
                print(f"[warn] model emotion unavailable: {e}")
                self.model_keyframes = []
        if self._model_enabled() and getattr(self, "model_face_var", None) is not None and self.model_face_var.get():
            if not (self._fresh_valid() and self._predict_face(quiet=True)):
                self.model_face_var.set(False)  # needs a fresh analysis of this take: tick it again
        self._update_source_badge()

    # ------------------------------------------------------------ background work indicator
    def _bg_thread(self, target, args=(), daemon=True):
        """Like threading.Thread(target, args), but shows the progress bar for as long as it runs."""
        panel = self

        class _Task:
            def start(_self):
                panel._busy_begin()

                def run():
                    try:
                        target(*args)
                    finally:
                        panel.after(0, panel._busy_end)
                threading.Thread(target=run, daemon=True).start()
        return _Task()

    def _busy_begin(self):
        self._busy_count = getattr(self, "_busy_count", 0) + 1
        if self._busy_count == 1 and hasattr(self, "progress"):
            self.progress.pack(fill="x", padx=18, pady=(0, 2), after=self._status_txt)
            self.progress.start(12)

    def _busy_end(self):
        self._busy_count = max(0, getattr(self, "_busy_count", 1) - 1)
        if self._busy_count == 0 and hasattr(self, "progress"):
            self.progress.stop()
            self.progress.pack_forget()

    def _model_file(self):
        """Path of the model file in use: Settings "model_path" (set by Choose model / Train model),
        else models/personalized_knn.joblib."""
        p = load_settings().get("model_path")
        return os.path.abspath(p) if p else os.path.abspath(os.path.join("models", "personalized_knn.joblib"))

    def _set_model_path(self, path):
        """Makes `path` the active model, forgets the old one, and refreshes everything that uses it."""
        st = load_settings()
        st["model_path"] = os.path.abspath(path)
        save_settings(st)
        self._knn_model = None
        self._knn_model_mtime = None
        self._load_model_emotion(force_reload=True)
        self._update_model_info()
        self._after_model_mode_change()

    def compare_models(self):
        """Pick two or more trained models and a test take; shows how each does on it, side by side."""
        models = filedialog.askopenfilenames(parent=self, title="Choose the models to compare (two or more)",
                                             initialdir=os.path.abspath("models"),
                                             filetypes=[("Trained model", "*.joblib"), ("All files", "*.*")])
        if not models:
            return
        take = filedialog.askopenfilename(parent=self, title="Choose the test take (.faceanim)",
                                          initialdir=os.path.abspath("recordings"),
                                          filetypes=[("Take project", "*.faceanim"), ("All files", "*.*")])
        if not take:
            return
        self.status_var.set(f"Comparing {len(models)} model(s) on {os.path.basename(take)}...")
        self._bg_thread(target=self._compare_models_worker, args=(list(models), take)).start()

    def _compare_models_worker(self, models, take):
        from ..models.personalized_knn import PersonalizedKNN, evaluate_on_take
        results = []
        for path in models:
            name = os.path.splitext(os.path.basename(path))[0]
            try:
                m = PersonalizedKNN.load(path)
                r = evaluate_on_take(m, take)
                em = getattr(m, "emotion_model", None)
                r["learners"] = (f"{em.label() if em is not None and hasattr(em, 'label') else 'KNN'} / "
                                 f"{m.label() if hasattr(m, 'label') else 'KNN'}, context {getattr(m, 'context', 0)}")
                results.append((name, r, None))
            except Exception as e:
                results.append((name, None, str(e)))
        self.after(0, self._show_comparison, take, results)

    def _show_comparison(self, take, results):
        self.status_var.set("Comparison ready.")
        win = tk.Toplevel(self)
        win.title("Compare models")
        win.geometry("760x640")
        win.configure(bg=BG)
        txt = tk.Text(win, bg=BG, fg=TEXT, font=("Courier", 9), relief="flat", wrap="none")
        sb = tk.Scrollbar(win, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", pady=12)
        txt.pack(fill="both", expand=True, padx=(12, 0), pady=12)
        ok = [(n, r) for n, r, e in results if r]
        lines = [f"Test take: {os.path.basename(take)} (audio only, as Model face). Lower is better everywhere.", ""]
        for n, r, e in results:
            if e:
                lines.append(f"{n}: could not test - {e}")
        if ok:
            colw = max(14, max(len(n) for n, _ in ok) + 2)
            rows = [("learners (emotion / face)", "learners", None),
                    ("windows compared", "windows", "{:d}"),
                    ("FACE, all (0..1)", "face_all", "{:.3f}"), ("  mouth", "face_mouth", "{:.3f}"),
                    ("  brows", "face_brows", "{:.3f}"), ("  eyes", "face_eyes", "{:.3f}"),
                    ("  with saved emotion", "face_saved", "{:.3f}"),
                    ("EMOTION vs saved curve", "emo_final", "{:.3f}"), ("EMOTION vs video face", "emo_face", "{:.3f}")]
            lines.append(" " * 28 + "".join(n[:colw - 1].ljust(colw) for n, _ in ok))
            for label, key, fmt in rows:
                vals = [r.get(key) for _, r in ok]
                best = None
                nums = [v for v in vals if isinstance(v, (int, float)) and key != "windows"]
                if fmt and len(nums) > 1:
                    best = min(nums)
                cells = []
                for v in vals:
                    if v is None:
                        c = "-"
                    elif fmt is None:
                        c = str(v)
                    else:
                        c = fmt.format(v) + (" *" if best is not None and v == best else "")
                    cells.append(c[:colw - 1].ljust(colw))
                lines.append(label.ljust(28) + "".join(cells))
            heads = sorted({h for _, r in ok for h in (r.get("head_deg") or {})})
            for h in heads:
                vals = [(r.get("head_deg") or {}).get(h) for _, r in ok]
                lines.append(f"HEAD {h} (degrees)".ljust(28)
                             + "".join(("-" if v is None else f"{v:.1f}").ljust(colw) for v in vals))
            lines += ["", "* = best of the models on that line.",
                      "\"with saved emotion\": the face model given the take's saved emotion curve instead of the",
                      "emotion model's guess - the gap to FACE, all shows how much a better emotion would help.", ""]
            for n, r in ok:
                worst = sorted(r["per_shape"].items(), key=lambda kv: -kv[1])[:6]
                lines.append(f"{n} - furthest off: " + ", ".join(f"{k} {v:.2f}" for k, v in worst))
            # FACS view: the predicted face as Action Units, against OpenFace's AUs for this take
            aus = [(n, r["au"]) for n, r in ok if r.get("au")]
            if aus:
                from ..emotion.facs_emotion import AU_NAMES
                lines += ["", "FACS VIEW - the face as Action Units, against OpenFace's reading of the video.",
                          "Correlation: 1 = rises and falls together, 0 = unrelated. HIGHER is better here.",
                          "\"video\" = the face tracked from the video (MediaPipe) - about the best a model can reach.", ""]
                fmt = lambda v: "-" if v is None else f"{v:+.2f}"
                lines.append("".ljust(28) + "".join(n[:colw - 1].ljust(colw) for n, _ in aus) + "video")
                lines.append("mean over AUs".ljust(28) + "".join(fmt(a["model"]).ljust(colw) for _, a in aus)
                             + fmt(aus[0][1]["video"]))
                for au in sorted(aus[0][1]["per_au"]):
                    label = f"  {au} {AU_NAMES.get(au, '')}"[:27].ljust(28)
                    cells = "".join(fmt(a["per_au"].get(au, (None, None))[0]).ljust(colw) for _, a in aus)
                    lines.append(label + cells + fmt(aus[0][1]["per_au"][au][1]))
            elif ok:
                lines += ["", "(No FACS view: this take has no OpenFace Action Units - re-run its extraction with",
                          " OpenFace installed and \"FACS emotion\" not skipped in Settings.)"]
        txt.insert("end", "\n".join(lines))
        txt.configure(state="disabled")

    def choose_model(self):
        """Pick any saved model file (.joblib) to use for the model emotion guess and Model face."""
        start = os.path.dirname(self._model_file())
        path = filedialog.askopenfilename(
            title="Choose a trained model", initialdir=start if os.path.isdir(start) else ".",
            filetypes=[("Trained models", "*.joblib"), ("All files", "*.*")])
        if not path:
            return
        try:
            from ..models.personalized_knn import PersonalizedKNN
            PersonalizedKNN.load(path)
        except Exception as e:
            messagebox.showerror("Not a usable model", f"Not a model file:\n{e}", parent=self)
            return
        self._set_model_path(path)
        self.status_var.set(f"Using model: {os.path.basename(path)}")

    def _update_model_info(self):
        """The always-visible model state next to the Model face tick: none / what it was trained on /
        a warning when its window+hop differ from the current Settings."""
        if not hasattr(self, "model_info_var"):
            return
        if hasattr(self, "wh_box"):
            self._sync_window_hop()
        path = self._model_file()
        if not self._model_enabled():
            self.model_info_var.set("model: off")
            self.model_info_label.configure(fg=TEXT_FAINT)
            return
        if not os.path.exists(path):
            self.model_info_var.set(f"model: {os.path.basename(path)} not found")
            self.model_info_label.configure(fg=TEXT_FAINT)
            return
        try:
            if getattr(self, "_knn_model", None) is None or getattr(self, "_knn_model_mtime", None) != os.path.getmtime(path):
                self._load_model_object()
            meta = getattr(self._knn_model, "meta", None) or {}
        except Exception as e:
            self.model_info_var.set("model: unreadable file")
            self.model_info_label.configure(fg=PLAYHEAD_C)
            return
        if not meta:
            from datetime import datetime
            saved = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%d %b %H:%M")
            self.model_info_var.set(f"model: {os.path.basename(path)} (saved {saved}, no training info)")
            self.model_info_label.configure(fg=TEXT_DIM)
            return
        st = load_settings()
        txt = (f"model: {os.path.basename(path)} · {meta['takes']} take(s) · {meta['windows']} windows · "
               f"{meta['window']}s/{meta['hop']}s")
        if (meta["window"], meta["hop"]) != (st["window_seconds"], st["hop_seconds"]):
            txt += f" · settings differ ({st['window_seconds']}/{st['hop_seconds']}s)"
            self.model_info_label.configure(fg=PLAYHEAD_C)
        else:
            self.model_info_label.configure(fg=MODEL_EMO_C)
        self.model_info_var.set(txt)

    def _model_mode(self):
        """True while "Model face" is on and a model prediction exists. In this mode nothing derived
        from the video's picture is used or shown (face guess, captured face curves/sliders); only the
        video image itself stays, for visual comparison."""
        return (getattr(self, "pred_face", None) is not None and getattr(self, "model_face_var", None) is not None
                and bool(self.model_face_var.get()))

    def _update_source_badge(self):
        """Badge on the video area saying where the face values come from: the trained model
        (predicted from the audio) or the face captured from the video."""
        if not hasattr(self, "video_badge"):
            return
        if getattr(self, "pred_face", None) is not None and self.model_face_var.get():
            text, bg, fg = "  MODEL FACE  ", MODEL_EMO_C, "#ffffff"
        elif self.facs_curves:
            text, bg, fg = "  captured face  ", PANEL2, TEXT_DIM
        else:
            text, bg, fg = "  no face data  ", PANEL2, TEXT_DIM
        if (text, bg) != getattr(self, "_badge_state", None):
            self._badge_state = (text, bg)
            self.video_badge.configure(text=text, bg=bg, fg=fg)
        # Tint the checkbox text too, so the tick itself shows the mode.
        if hasattr(self, "model_face_check"):
            self.model_face_check.configure(fg=(MODEL_EMO_C if bg == MODEL_EMO_C else TEXT))
        self._update_pipeline_graph()

    def _regrid_keyframes(self, kfs):
        """Saved emotion edits from an older version can be sparse (a point every few seconds) instead of
        one per window. Those are spread onto the window grid (the voice guess's times, else every hop),
        blending linearly between the saved points, so the timeline, multi-select and model training see
        the usual one point per window. Edits already on the grid are returned unchanged."""
        if not kfs or len(kfs) < 2:
            return kfs
        kfs = sorted(kfs, key=lambda k: k["t"])
        hop = float(load_settings().get("hop_seconds") or 0.25)
        gaps = np.diff([k["t"] for k in kfs])
        if float(np.median(gaps)) <= 1.5 * hop:
            return kfs
        grid = [k["t"] for k in (self.voice_keyframes or [])]
        if not grid:
            end = self.duration or kfs[-1]["t"]
            grid = list(np.arange(hop, end, hop))
        ts = np.array([k["t"] for k in kfs], float)
        vs = np.array([k["v"] for k in kfs], float)
        avals = np.array([k["a"] for k in kfs], float)
        out = []
        for t in grid:
            near = kfs[int(np.argmin(np.abs(ts - t)))]
            v, a = float(np.interp(t, ts, vs)), float(np.interp(t, ts, avals))
            out.append({"t": float(t), "v": v, "a": a, "label": near.get("label", ""), "confidence": 1.0})
        msg = (f"These saved emotion edits had {len(kfs)} points; spread onto the {hop:g} s window grid "
               f"({len(out)} points). Save edits to keep it that way.")
        if hasattr(self, "status_var"):
            self.status_var.set(msg)
        else:  # still starting up: shown once the status line exists
            self.after(500, lambda: self.status_var.set(msg))
        return out

    def _seed_final_keyframes(self):
        """
        Initializes the editable "final" curve (the 4th circumplex marker,
        alongside the read-only voice/text/face guesses) as a deep copy of
        the voice guess - the practitioner's starting point before
        correcting it by hand. A deep copy, not the same list/dicts, so
        dragging/correcting the final curve never mutates the voice
        reference it started from.

        Only called when there's no previously-saved edited curve to load
        instead (see _apply_project_manifest, which loads
        edits["emotion_keyframes_json"] into self.keyframes directly when
        one exists, skipping this).
        """
        # Starts from the personalized model's emotion when there is one; else a mix of the guesses (at the voice
        # guess's times): setting "start_mix", by default face 35%, FACS emotion 35%, voice 25%, rescaled over
        # the guesses this take has; else the voice guess alone.
        model_k = getattr(self, "model_keyframes", None)
        if model_k:
            self.keyframes = copy.deepcopy(model_k)
        else:
            self.keyframes = copy.deepcopy(self.voice_keyframes)
            mix = dict(load_settings().get("start_mix") or {})
            video = [] if self._model_mode() else [("face", self.face_keyframes),
                                                   ("facs", getattr(self, "facs_keyframes", []))]
            parts = [(float(mix.get(n, 0)), kfs) for n, kfs in video if kfs and float(mix.get(n, 0)) > 0]
            if self.keyframes and parts:
                wv = max(0.0, float(mix.get("voice", 0.25)))
                for k in self.keyframes:
                    sv, sa, sw = wv * k["v"], wv * k["a"], wv
                    for w, kfs in parts:
                        f = _interp_kf(kfs, k["t"])
                        if f:
                            sv, sa, sw = sv + w * f["v"], sa + w * f["a"], sw + w
                    if sw > 0:
                        k["v"], k["a"] = sv / sw, sa / sw
        self.has_emotion = bool(self.keyframes)
        self.selected_kf = 0

    @staticmethod
    def _face_csv(blendshapes_csv, facs_csv):
        """Which per-frame face file to load: the 52 MediaPipe blendshapes or OpenFace AUs,
        following Settings -> "Face target" and falling back to whichever exists."""
        order = ([blendshapes_csv, facs_csv] if load_settings().get("face_target", "blendshapes") == "blendshapes"
                 else [facs_csv, blendshapes_csv])
        for path in order:
            if path and os.path.exists(path):
                return path
        return None

    def _load_facs(self, path):
        if path and os.path.exists(path):
            self.au_names, self.facs_curves = load_facs_csv(path)
            self.has_facs = True
        else:
            print(f"[warn] no FACS CSV at {path!r} - FACS track left empty")
            self.au_names = []
            self.facs_curves = {}
            self.has_facs = False
        self.active_au = self.au_names[0] if self.au_names else None
        self._facs_orig = {n: [list(p) for p in pts] for n, pts in self.facs_curves.items()}
        self._face_cache = None
        self._undo, self._redo = [], []  # a newly loaded take starts with a clean history
        self.sel = None
        self._update_undo_buttons()
        self._load_rhubarb_cues()
        if hasattr(self, "slider_inner"):
            self._refresh_sliders(rebuild=True)

    # ------------------------------------------------------------ Rhubarb lip-sync layer
    def _rhubarb_path(self):
        d, name = self._take_dir_and_name()
        return os.path.join(d, f"{name}_rhubarb.json")

    def _load_rhubarb_cues(self):
        self.rhubarb_cues = []
        self.after(400, self._rhubarb_ensure)  # ticked and no cues for this take: run it
        if self._raw_load:
            return  # media only: no saved files from earlier runs
        try:
            if (self.args.video or self.args.audio) and os.path.exists(self._rhubarb_path()):
                self.rhubarb_cues = rhubarb.load_cues(self._rhubarb_path())
        except Exception as e:
            print(f"[warn] could not read Rhubarb cues: {e}")

    def run_rhubarb(self, quiet=False):
        """Starts Rhubarb on the loaded audio. Returns True if it started."""
        if not self.args.audio or not os.path.exists(self.args.audio):
            if not quiet:
                messagebox.showinfo("Rhubarb", "Load a take with audio first.", parent=self)
            return False
        exe = load_settings().get("rhubarb_exe")
        if not exe or not os.path.exists(exe):
            if not quiet:
                messagebox.showinfo("Rhubarb", "Set the rhubarb.exe path in Settings first.", parent=self)
            return False
        text = self.transcript_text.get("1.0", "end").strip()
        self.status_var.set("Running Rhubarb...")
        self._bg_thread(target=self._rhubarb_worker, args=(exe, self.args.audio, text, self._rhubarb_path()),
                         daemon=True).start()
        return True

    def _rhubarb_active(self):
        """Rhubarb is ticked and there are cues to mix."""
        v = getattr(self, "rhubarb_on_var", None)
        return bool(v is not None and v.get() and getattr(self, "rhubarb_cues", None))

    def _on_rhubarb_toggle(self):
        self._rhubarb_flag = bool(self.rhubarb_on_var.get())
        if self._rhubarb_flag and not getattr(self, "rhubarb_cues", None):
            if not self.run_rhubarb():
                self.rhubarb_on_var.set(False)
                self._rhubarb_flag = False
        self._save_ticks()
        self._refresh_sliders()
        self._update_pipeline_graph()
        self._send_to_unity()

    def _rhubarb_ensure(self):
        """After a take loads: with Rhubarb ticked and no cues yet, run it quietly."""
        if getattr(self, "_rhubarb_flag", False) and not getattr(self, "rhubarb_cues", None):
            self.run_rhubarb(quiet=True)

    def _rhubarb_worker(self, exe, audio, text, out):
        try:
            cues = rhubarb.run_rhubarb(audio, exe, out, dialog_text=text)
            self.after(0, self._rhubarb_done, cues, None)
        except Exception as e:
            self.after(0, self._rhubarb_done, None, str(e))

    def _rhubarb_done(self, cues, err):
        if err:
            self.status_var.set(f"Rhubarb failed: {err}")
            self.rhubarb_on_var.set(False)
            self._rhubarb_flag = False
            self._save_ticks()
            self._refresh_sliders()
            self._update_pipeline_graph()
            return
        self.rhubarb_cues = cues
        self._refresh_sliders()
        self._update_pipeline_graph()
        self.status_var.set(f"Rhubarb done: {len(cues)} cues.")
        self._send_to_unity()

    def _rhubarb_strength_at(self, t):
        if RHUBARB_PER_KEYFRAME:
            return rhubarb.strength_at(self.keyframes, t)
        return self.rhubarb_strength

    def _on_rhubarb_slider(self, value):
        if getattr(self, "_slider_updating", False):
            return
        if not RHUBARB_PER_KEYFRAME:
            self.rhubarb_strength = float(value) / 100.0
            self._save_ticks()
            self._send_to_unity()
            return
        if self.keyframes and 0 <= self.selected_kf < len(self.keyframes):
            idx = self.selected_kf
            k = self.keyframes[idx]
            old = self._kf_state(k)
            k["rhubarb"] = float(value) / 100.0
            self._record(("kf", idx), old, self._kf_state(k), lambda st, i=idx: self._set_kf_state(i, st))
            self._send_to_unity()

    def _load_text_emotion(self, path):
        """Text-emotion guess (read-only reference marker) - see facepipeline.emotion.text_emotion."""
        if path and os.path.exists(path):
            self.text_keyframes = load_va_curve_csv(path)
            self.has_text_emotion = True
        else:
            self.text_keyframes = []
            self.has_text_emotion = False

    def _load_face_emotion(self, path):
        """Face-emotion guess (read-only reference marker) - see facepipeline.emotion.face_emotion."""
        if path and os.path.exists(path):
            self.face_keyframes = load_va_curve_csv(path)
            self.has_face_emotion = True
        else:
            self.face_keyframes = []
            self.has_face_emotion = False
        self._load_facs_emotion(getattr(self.args, "facs_csv", None) if hasattr(self, "args") else None)

    def _load_facs_emotion(self, path):
        """FACS emotion guess (read-only reference): emotion read from the take's OpenFace Action Units by the
        classic AU combinations - see facepipeline.emotion.facs_emotion. Worked out here from <take>_facs.csv."""
        self.facs_keyframes = []
        if not (path and os.path.exists(path)):
            return
        try:
            from ..emotion import facs_emotion
            names, curves = load_facs_csv(path)
            if not facs_emotion.is_au_names(names):
                return
            st = load_settings()
            rows = facs_emotion.analyze_curves(names, curves, st["window_seconds"], st["hop_seconds"])
            self.facs_keyframes = _keyframes_from_va_rows(rows)
        except Exception as e:
            print(f"[warn] FACS emotion unavailable: {e}")

    def _load_transcript(self, path):
        self.transcript = load_transcript_json(path) if path else None

    def _apply_project_manifest(self, manifest):
        """
        Loads every track from a resolved .faceanim manifest (see
        facepipeline.io.load_project_file). Where the practitioner has
        previously saved corrections (manifest["edits"]), those are loaded
        in place of the raw automatic guess - reopening a project resumes
        your work instead of throwing it away in favor of the original
        auto-mapping. self.args is updated to match, so Save edits/re-export
        and the header/note readouts all reflect what's actually loaded.
        """
        edits = manifest.get("edits") or {}
        self._raw_load = False
        self._fresh_voice = None

        self.args.video = manifest.get("video")
        self.args.audio = manifest.get("audio")
        self.args.emotion_csv = manifest.get("emotion_csv")
        self.args.facs_csv = manifest.get("facs_csv")
        self.args.audio_features_csv = manifest.get("audio_features_csv")
        self.args.blendshapes_csv = manifest.get("blendshapes_csv")
        self.args.text_emotion_csv = manifest.get("text_emotion_csv")
        self.args.face_emotion_csv = manifest.get("face_emotion_csv")
        self.args.transcript_json = manifest.get("transcript_json")

        self._load_video(self.args.video)
        self._load_audio(self.args.audio)

        self._load_voice_emotion(self.args.emotion_csv)
        emotion_keyframes_json = edits.get("emotion_keyframes_json")
        if emotion_keyframes_json and os.path.exists(emotion_keyframes_json):
            self.keyframes = self._regrid_keyframes(load_keyframes_json(emotion_keyframes_json))
            self.has_emotion = bool(self.keyframes)
            self.selected_kf = 0
            seed_after_face = False
        else:
            seed_after_face = True

        facs_edited_csv = (edits.get("blendshapes_edited_csv")
                           if load_settings().get("face_target", "blendshapes") == "blendshapes"
                           else edits.get("facs_edited_csv"))
        self._load_facs(facs_edited_csv if facs_edited_csv and os.path.exists(facs_edited_csv)
                         else self._face_csv(self.args.blendshapes_csv, self.args.facs_csv))

        self._load_text_emotion(self.args.text_emotion_csv)
        self._load_face_emotion(self.args.face_emotion_csv)
        if seed_after_face:
            self._seed_final_keyframes()

        transcript_edited_json = edits.get("transcript_edited_json")
        self._load_transcript(transcript_edited_json if transcript_edited_json and os.path.exists(transcript_edited_json)
                               else self.args.transcript_json)

        return bool(emotion_keyframes_json or facs_edited_csv or transcript_edited_json)

    # ------------------------------------------------------------ info text
    def _update_info_labels(self):
        """Refreshes the header/note/transcript readouts - called at startup and after each new take."""
        src = os.path.basename(self.args.video) if self.has_video else "no video loaded"
        self.header_var.set(f"{src}  ·  {self.duration:.1f}s  ·  {self.fps:.0f}fps")

        if not self.transcript:
            self.transcript_status_var.set("(none yet)")
            self._set_transcript_text("")
        else:
            mode = self.transcript.get("mode", "transcription")
            if mode == "alignment":
                ratio = self.transcript.get("match_ratio", 1.0)
                flag = "" if ratio >= 0.8 else f"  [!] only {ratio:.0%} match to script"
                self.transcript_status_var.set(f"[aligned to script]{flag}")
            elif mode == "manual":
                self.transcript_status_var.set("[manually edited, not re-aligned]")
            else:
                self.transcript_status_var.set("[transcribed]")
            self._set_transcript_text(self.transcript.get("text", ""))

    def _set_transcript_text(self, text):
        self.transcript_text.delete("1.0", "end")
        self.transcript_text.insert("1.0", text)

    # -------------------------------------------------------------- layout
    def _fill_screen(self):
        """Opens maximised (fills the screen, taskbar still visible). The timeline takes the extra
        height (its lanes get taller); everything else keeps its size."""
        try:
            self.state("zoomed")            # Windows (and macOS)
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)  # Linux
            except tk.TclError:
                self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight() - 80}+0+0")

    def _build_layout(self):
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=18, pady=(14, 8))
        tk.Label(head, text="Enrollment panel", bg=BG, fg=TEXT,
                 font=("Helvetica", 13, "bold")).pack(side="left")
        tk.Label(head, textvariable=self.header_var,
                 bg=BG, fg=TEXT_DIM, font=("Courier", 10)).pack(side="right")

        stage = tk.Frame(self, bg=BG)
        stage.pack(fill="x", padx=18)

        self.video_canvas = tk.Canvas(stage, width=430, height=200, bg="#0d0e12",
                                       highlightthickness=1, highlightbackground=LINE)
        self.video_canvas.pack(side="left", fill="y")
        self.video_canvas.bind("<Configure>", self._on_video_resize)
        self.video_badge = tk.Label(self.video_canvas, text="", font=("Helvetica", 9, "bold"), bd=0)
        self.video_badge.place(x=6, y=6)
        self._badge_state = None

        self._build_circumplex(stage)

        # Emotion values panel, scrollable (it holds more than fits): everything below packs into "meta".
        meta_outer = tk.Frame(stage, bg=PANEL, width=275, height=260,
                              highlightthickness=1, highlightbackground=LINE)
        meta_outer.pack(side="left", fill="both", padx=(10, 0))
        meta_outer.pack_propagate(False)
        meta_sb = tk.Scrollbar(meta_outer, orient="vertical")
        meta_sb.pack(side="right", fill="y")
        meta_canvas = tk.Canvas(meta_outer, bg=PANEL, highlightthickness=0, yscrollcommand=meta_sb.set)
        meta_canvas.pack(side="left", fill="both", expand=True)
        meta_sb.configure(command=meta_canvas.yview)
        meta = tk.Frame(meta_canvas, bg=PANEL)
        meta_win = meta_canvas.create_window((0, 0), window=meta, anchor="nw")
        meta.bind("<Configure>", lambda e: meta_canvas.configure(scrollregion=meta_canvas.bbox("all")))
        meta_canvas.bind("<Configure>", lambda e: meta_canvas.itemconfigure(meta_win, width=e.width))
        meta_wheel = lambda e: meta_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")
        meta_outer.bind("<Enter>", lambda e: meta_outer.bind_all("<MouseWheel>", meta_wheel))
        meta_outer.bind("<Leave>", lambda e: meta_outer.unbind_all("<MouseWheel>"))
        tk.Label(meta, text="Emotion values", bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(fill="x", padx=10, pady=(8, 0))

        def meta_row(title, var, color=None):
            tk.Label(meta, text=title, bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                      anchor="w").pack(fill="x", padx=10, pady=(10, 0))
            tk.Label(meta, textvariable=var, bg=PANEL, fg=color or TEXT_DIM,
                      font=("Courier", 9, "bold" if color else "normal"),
                      anchor="w", wraplength=200, justify="left").pack(fill="x", padx=10)

        self.emotion_var = tk.StringVar()
        self.facs_var = tk.StringVar()
        meta_row("Final emotion (editable)", self.emotion_var, color=EMOTION_C)

        # "Guesses" used to be one Label with all three lines in a single StringVar, which meant
        # hovering it could only mean "hovering the whole block" - there was no way to bind hover
        # to just the word "voice:"/"text:"/"face:" the way the legend under the pad already did.
        # Split into three separate Labels, one per guess, each individually hoverable - hovering
        # the literal "voice:"/"text:"/"face:" line here now dims the *other two* guess dots in the
        # circumplex, same effect as hovering that guess's legend swatch/word or its timeline dots.
        tk.Label(meta, text="Guesses", bg=PANEL, fg=TEXT,
                  font=("Helvetica", 9, "bold"), anchor="w").pack(fill="x", padx=10, pady=(10, 0))
        self.voice_guess_var = tk.StringVar()
        self.text_guess_var = tk.StringVar()
        self.face_guess_var = tk.StringVar()
        self.model_guess_var = tk.StringVar()
        self.facs_guess_var = tk.StringVar()
        self.match_btns = {}
        for which, var in [("voice", self.voice_guess_var), ("text", self.text_guess_var),
                            ("face", self.face_guess_var), ("facs", self.facs_guess_var),
                            ("model", self.model_guess_var)]:
            row = tk.Frame(meta, bg=PANEL)
            row.pack(fill="x", padx=10)
            lbl = tk.Label(row, textvariable=var, bg=PANEL,
                            fg={"voice": VOICE_EMO_C, "text": TEXT_EMO_C, "face": FACE_EMO_C, "facs": FACS_EMO_C,
                                "model": MODEL_EMO_C}[which],
                            font=("Courier", 9, "bold"), anchor="w", wraplength=190, justify="left")
            lbl.pack(side="left", fill="x", expand=True)
            lbl.bind("<Enter>", lambda e, w=which: self._on_guess_hover(w))
            lbl.bind("<Leave>", lambda e: self._on_guess_hover_end())
            btn = tk.Button(row, text="match value", command=lambda w=which: self._match_guess(w),
                            bg=PANEL2, fg=TEXT, relief="flat", bd=0, padx=4, pady=0, font=("Helvetica", 7),
                            state="disabled")
            btn.pack(side="right")
            self.match_btns[which] = btn

        # (The "Active AU curve" readout and the "Edit AU" buttons were removed from this panel: the face
        # sliders do that job now. self.facs_var is still kept up to date, just not shown.)

        # Output difference: Model face (from audio) against what the loaded video shows.
        diff_head = tk.Frame(meta, bg=PANEL)
        diff_head.pack(fill="x", padx=10, pady=(10, 0))
        tk.Label(diff_head, text="Output difference", bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(side="left")
        self.diff_btn = tk.Button(diff_head, text="details", command=self._show_output_diff, bg=PANEL2, fg=TEXT,
                                  relief="flat", bd=0, padx=4, pady=0, font=("Helvetica", 7), state="disabled")
        self.diff_btn.pack(side="right")
        self.diff_var = tk.StringVar(value="")
        tk.Label(meta, textvariable=self.diff_var, bg=PANEL, fg=TEXT_DIM, font=("Courier", 8),
                 anchor="w", justify="left", wraplength=225).pack(fill="x", padx=10)

        self._build_pipeline_graph(stage)
        self._build_slider_panel(stage)

        transcript_frame = tk.Frame(self, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        transcript_frame.pack(fill="x", padx=18, pady=(8, 0))
        t_head = tk.Frame(transcript_frame, bg=PANEL)
        t_head.pack(fill="x", padx=10, pady=(8, 0))
        tk.Label(t_head, text="Transcript (editable)", bg=PANEL, fg=TEXT,
                 font=("Helvetica", 9, "bold")).pack(side="left")
        tk.Label(t_head, textvariable=self.transcript_status_var, bg=PANEL, fg=TEXT_DIM,
                 font=("Helvetica", 8)).pack(side="left", padx=10)
        tk.Button(t_head, text="Re-align to audio", command=self.realign_transcript, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=8).pack(side="right")
        self.transcript_text = tk.Text(transcript_frame, height=3, bg=PANEL2, fg=TEXT,
                                        insertbackground=TEXT, relief="flat", wrap="word")
        self.transcript_text.pack(fill="x", padx=10, pady=(4, 10))
        # Highlighted while hovering a text-emotion guess dot - see _highlight_word().
        self.transcript_text.tag_configure("word_hi", background="#ffe08a")

        transport = tk.Frame(self, bg=BG)
        transport.pack(fill="x", padx=18, pady=(10, 4))
        tk.Button(transport, text="\u25c0\u2759", command=lambda: self._step_frame(-1), bg=PANEL2, fg=TEXT,
                  relief="flat", width=3, bd=0).pack(side="left")          # previous frame
        self.play_btn = tk.Button(transport, text="▶", command=self.toggle_play, bg=PANEL2,
                                    fg=TEXT, relief="flat", width=3, bd=0)
        self.play_btn.pack(side="left", padx=(2, 0))
        tk.Button(transport, text="\u2759\u25b6", command=lambda: self._step_frame(1), bg=PANEL2, fg=TEXT,
                  relief="flat", width=3, bd=0).pack(side="left", padx=(2, 0))  # next frame
        self.time_var = tk.StringVar()
        tk.Label(transport, textvariable=self.time_var, bg=BG, fg=TEXT_DIM,
                  font=("Courier", 10)).pack(side="left", padx=10)
        # Playback speed: video, timeline, face output and sound all follow (the sound plays like a slowed or
        # sped-up tape, so its pitch changes with it).
        self.play_speed = 1.0
        tk.Label(transport, text="Speed", bg=BG, fg=TEXT_DIM, font=("Helvetica", 9)).pack(side="left")
        self.speed_scale = tk.Scale(transport, from_=PLAY_SPEED_MIN, to=PLAY_SPEED_MAX, resolution=PLAY_SPEED_STEP,
                                    orient="horizontal", length=110, showvalue=True, command=self._on_speed_change,
                                    bg=BG, fg=TEXT, troughcolor=PANEL2, highlightthickness=0, bd=0,
                                    font=("Helvetica", 8), sliderlength=14)
        self.speed_scale.set(1.0)
        self.speed_scale.pack(side="left", padx=(2, 4))
        # Keep pitch: slowed or sped-up sound keeps its pitch (time-stretched, as video players do); untick for
        # the plain tape-style speed change.
        self.keep_pitch_var = tk.BooleanVar(value=True)
        tk.Checkbutton(transport, text="Keep pitch", variable=self.keep_pitch_var,
                       command=self._restart_audio_at_speed, bg=BG, fg=TEXT, selectcolor=PANEL2,
                       activebackground=BG, activeforeground=TEXT, font=("Helvetica", 9)).pack(side="left", padx=(0, 10))
        self.speed_scale.bind("<ButtonPress-1>", lambda e: setattr(self, "_speed_dragging", True))
        self.speed_scale.bind("<ButtonRelease-1>", lambda e: (setattr(self, "_speed_dragging", False),
                                                              self._restart_audio_at_speed()))
        tk.Button(transport, text="Record take", command=self.open_record_dialog, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(10, 0))
        tk.Button(transport, text="Open project", command=self.open_project, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        tk.Button(transport, text="Load existing take", command=self.open_existing_take, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        self.audio_only_var = tk.BooleanVar(value=False)
        tk.Checkbutton(transport, text="audio only", variable=self.audio_only_var, bg=BG, fg=TEXT,
                       selectcolor=PANEL2, activebackground=BG, activeforeground=TEXT).pack(side="left")
        tk.Button(transport, text="Settings", command=self.open_settings_dialog, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        self.undo_btn = tk.Button(transport, text="↶ Undo", command=self.undo, bg=PANEL2, fg=TEXT,
                                  relief="flat", bd=0, padx=8, state="disabled")
        self.undo_btn.pack(side="left", padx=(14, 0))
        self.redo_btn = tk.Button(transport, text="↷ Redo", command=self.redo, bg=PANEL2, fg=TEXT,
                                  relief="flat", bd=0, padx=8, state="disabled")
        self.redo_btn.pack(side="left", padx=(4, 0))
        self.bind("<Control-z>", self.undo)
        self.bind("<Control-y>", self.redo)
        self.bind("<Control-Shift-Z>", self.redo)
        # Second button row: analysis and model controls (row 1 above is files + playback; row 3 is Unity output).
        transport2 = tk.Frame(self, bg=BG)
        transport2.pack(fill="x", padx=18, pady=(0, 4), after=transport)
        tk.Button(transport2, text="Run extraction", command=self.rerun_extraction, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        # Transcribing (Whisper) is the slowest part of analysis; untick it to skip the transcript and word emotion.
        self.transcribe_var = tk.BooleanVar(value=bool(load_settings().get("transcribe", True)))
        tk.Checkbutton(transport2, text="Transcribe", variable=self.transcribe_var, command=self._on_transcribe_toggle,
                       bg=BG, fg=TEXT, selectcolor=PANEL2, activebackground=BG,
                       activeforeground=TEXT).pack(side="left", padx=(6, 0))
        self.model_face_var = tk.BooleanVar(value=False)
        self.model_face_check = tk.Checkbutton(transport2, text="Model face (from audio)", variable=self.model_face_var,
                       command=self._on_model_face_toggle, bg=BG, fg=TEXT, selectcolor=PANEL2,
                       activebackground=BG, activeforeground=TEXT)
        self.model_face_check.pack(side="left", padx=(10, 0))
        # In Model face mode: show/send the face tracked from the video instead of the prediction, to compare.
        self._show_video_face = False
        self.face_source_btn = tk.Button(transport2, text="Show video face", command=self._toggle_face_source,
                                         bg=PANEL2, fg=TEXT, relief="flat", bd=0, padx=8, state="disabled")
        self.face_source_btn.pack(side="left", padx=(6, 0))
        # Live: the model on your voice as you speak (and the camera alongside, optionally).
        self.live_btn = tk.Button(transport2, text="Go live", command=self._toggle_live, bg=PANEL2, fg=TEXT,
                                  relief="flat", bd=0, padx=10)
        self.live_btn.pack(side="left", padx=(6, 0))
        self.model_info_var = tk.StringVar(value="")
        self.model_info_label = tk.Label(transport2, textvariable=self.model_info_var, bg=BG, fg=TEXT_DIM,
                                         font=("Courier", 8))
        self.model_info_label.pack(side="left", padx=(4, 0))
        tk.Button(transport2, text="Train model", command=self.train_model, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        tk.Button(transport2, text="Compare models", command=self.compare_models, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        tk.Button(transport2, text="Choose model", command=self.choose_model, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))
        self.use_model_var = tk.BooleanVar(value=True)
        tk.Checkbutton(transport2, text="Use model", variable=self.use_model_var, command=self._on_use_model_toggle,
                       bg=BG, fg=TEXT, selectcolor=PANEL2, activebackground=BG,
                       activeforeground=TEXT).pack(side="left", padx=(6, 0))
        # A row of its own under the model controls (row 2 ran off the screen): the rest of the model row.
        transport2b = tk.Frame(self, bg=BG)
        transport2b.pack(fill="x", padx=18, pady=(0, 4), after=transport2)
        # Placeholder - not wired up yet. Will let the practitioner add a good inference run
        # (audio + corrected emotion + predicted face values) to the enrollment data.
        tk.Button(transport2b, text="Add run to enrollment", state="disabled", bg=PANEL2, fg=TEXT_DIM,
                  relief="flat", bd=0, padx=10).pack(side="left", padx=(6, 0))

        # Analysis window: a loaded model decides it (shown read-only); with no model, one box (hop = half).
        self.wh_label_var = tk.StringVar(value="")
        self.wh_label = tk.Label(transport2b, textvariable=self.wh_label_var, bg=BG, fg=TEXT_DIM, font=("Courier", 8))
        self.wh_box = tk.Frame(transport2b, bg=BG)
        tk.Label(self.wh_box, text="Window length (s)", bg=BG, fg=TEXT_DIM, font=("Helvetica", 9)).pack(side="left", padx=(0, 2))
        window_entry = tk.Entry(self.wh_box, textvariable=self.window_var, width=5, bg=PANEL2, fg=TEXT,
                                 insertbackground=TEXT, relief="flat")
        window_entry.pack(side="left")
        window_entry.bind("<Return>", self._apply_window_hop)
        window_entry.bind("<FocusOut>", self._apply_window_hop)
        self._sync_window_hop()

        # Third row: what is sent out.
        transport3 = tk.Frame(self, bg=BG)
        transport3.pack(fill="x", padx=18, pady=(0, 4), after=transport2b)
        self.send_unity_var = tk.BooleanVar(value=False)
        self._unity_sender = None
        self._unity_sent, self._unity_label_t = 0, 0.0
        self.unity_status_var = tk.StringVar(value="")
        tk.Checkbutton(transport3, text="Send", variable=self.send_unity_var,
                       command=self._on_unity_toggle, bg=BG, fg=TEXT, selectcolor=PANEL2,
                       activebackground=BG, activeforeground=TEXT).pack(side="left", padx=(10, 0))
        tk.Label(transport3, textvariable=self.unity_status_var, bg=BG, fg=TEXT_DIM,
                 font=("Courier", 8)).pack(side="left")
        self.zero_rest_var = tk.BooleanVar(value=False)
        tk.Checkbutton(transport3, text="Zero resting face", variable=self.zero_rest_var,
                       command=self._on_zero_rest_toggle, bg=BG, fg=TEXT, selectcolor=PANEL2,
                       activebackground=BG, activeforeground=TEXT).pack(side="left", padx=(10, 0))
        self.send_head_var = tk.BooleanVar(value=False)
        tk.Checkbutton(transport3, text="Send head movement", variable=self.send_head_var,
                       command=self._on_head_toggle, bg=BG, fg=TEXT, selectcolor=PANEL2,
                       activebackground=BG, activeforeground=TEXT).pack(side="left", padx=(10, 0))
        self.rhubarb_on_var = tk.BooleanVar(value=False)
        tk.Checkbutton(transport3, text="Rhubarb", variable=self.rhubarb_on_var, command=self._on_rhubarb_toggle,
                       bg=BG, fg=TEXT, selectcolor=PANEL2, activebackground=BG,
                       activeforeground=TEXT).pack(side="left", padx=(10, 0))
        tk.Label(transport3, text=("Strength (this keyframe)" if RHUBARB_PER_KEYFRAME else "Strength"), bg=BG,
                 fg=TEXT_DIM, font=("Helvetica", 9)).pack(side="left", padx=(4, 0))
        self.rhubarb_scale = tk.Scale(transport3, from_=0, to=100, resolution=1, orient="horizontal", length=120,
                                      width=10, sliderlength=14, bg=BG, fg=TEXT, troughcolor=PANEL2,
                                      highlightthickness=0, bd=0, command=self._on_rhubarb_slider)
        self._slider_updating = True
        self.rhubarb_scale.set(int(rhubarb.DEFAULT_STRENGTH * 100))
        self._slider_updating = False
        self.rhubarb_scale.pack(side="left", padx=(4, 0))
        self.rhubarb_note_var = tk.StringVar(value="")
        tk.Label(transport3, textvariable=self.rhubarb_note_var, bg=BG, fg=TEXT_DIM,
                 font=("Helvetica", 8)).pack(side="left")
        tk.Label(transport3, text="Boost all", bg=BG, fg=TEXT, font=("Helvetica", 9)).pack(side="left", padx=(14, 0))
        self.boost_scale = tk.Scale(transport3, from_=1.0, to=3.0, resolution=0.01, orient="horizontal", length=120,
                                    width=10, sliderlength=14, bg=BG, fg=TEXT, troughcolor=PANEL2,
                                    highlightthickness=0, bd=0, command=self._on_boost)
        self._boost_updating = True
        self.boost_scale.set(1.0)
        self.after(100, lambda: setattr(self, "_boost_updating", False))
        self.boost_scale.pack(side="left", padx=(4, 0))
        self.boost_scale.bind("<ButtonRelease-1>", lambda e: self._save_ticks())  # save once the drag ends
        tk.Label(transport3, text="Boost brows", bg=BG, fg=TEXT, font=("Helvetica", 9)).pack(side="left", padx=(14, 0))
        self.brow_scale = tk.Scale(transport3, from_=1.0, to=4.0, resolution=0.05, orient="horizontal", length=120,
                                   width=10, sliderlength=14, bg=BG, fg=TEXT, troughcolor=PANEL2,
                                   highlightthickness=0, bd=0, command=self._on_brow_boost)
        self._brow_updating = True
        self.brow_scale.set(self.brow_boost)
        self.after(100, lambda: setattr(self, "_brow_updating", False))
        self.brow_scale.pack(side="left", padx=(4, 0))
        self.brow_scale.bind("<ButtonRelease-1>", lambda e: self._save_ticks())
        self._refresh_sliders()  # sets the Rhubarb strength slider and note

        # Status/error text gets its own full-width line under the buttons. It is a read-only Text
        # (not a Label) so you can select it with the mouse and copy it (Ctrl+C, or Ctrl+A for all).
        status_txt = tk.Text(self, height=1, bg=BG, fg=TEXT, font=("Helvetica", 10), relief="flat",
                             bd=0, highlightthickness=0, wrap="word", cursor="xterm",
                             selectbackground="#3a4a7a", selectforeground="#ffffff")
        status_txt.pack(fill="x", padx=18, after=transport3)
        self._status_txt = status_txt
        # Moving bar shown while anything runs in the background (analysis, training, Rhubarb, loading...).
        self.progress = ttk.Progressbar(self, mode="indeterminate", length=200)

        def _show_status(*_):
            status_txt.configure(state="normal")
            status_txt.delete("1.0", "end")
            status_txt.insert("1.0", self.status_var.get())
            status_txt.update_idletasks()
            try:
                lines = int(status_txt.count("1.0", "end", "displaylines")[0])
            except (TypeError, IndexError, tk.TclError):
                lines = 1
            status_txt.configure(height=max(1, min(8, lines)), state="disabled")

        status_txt.bind("<Button-1>", lambda e: status_txt.focus_set())
        status_txt.bind("<Control-a>", lambda e: (status_txt.tag_add("sel", "1.0", "end"), "break")[1])
        status_txt.bind("<Configure>", _show_status)
        self.status_var.trace_add("write", _show_status)
        # Every message is also appended to panel_status.log.

        def _log_status(*_):
            msg = self.status_var.get()
            if msg:
                try:
                    with open("panel_status.log", "a", encoding="utf-8") as f:
                        f.write(msg + "\n")
                except OSError:
                    pass
        self.status_var.trace_add("write", _log_status)
        tk.Button(transport, text="Save edits", command=self.save_edits, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="right")

        tl_frame = tk.Frame(self, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        tl_frame.pack(fill="both", expand=True, padx=18, pady=(0, 10))  # gets the spare height

        tl_body = tk.Frame(tl_frame, bg=PANEL)
        tl_body.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        # No header row: the title sits in the gutter's top corner (beside the time ruler) and the zoom
        # buttons float at the ruler's right end, so the lanes get all the height.
        tl_head = tk.Frame(tl_body, bg=PANEL)
        small = dict(bg=PANEL2, fg=TEXT, relief="flat", bd=0, pady=0, font=("Helvetica", 8))
        tk.Button(tl_head, text="Fit", command=self.zoom_fit, padx=6, **small).pack(side="right")
        tk.Button(tl_head, text="+", command=self.zoom_in, width=2, **small).pack(side="right", padx=(0, 4))
        tk.Label(tl_head, textvariable=self.zoom_var, bg=PANEL, fg=TEXT_DIM,
                 font=("Courier", 8), width=6, anchor="center").pack(side="right")
        tk.Button(tl_head, text="−", command=self.zoom_out, width=2, **small).pack(side="right", padx=(4, 4))

        # Fixed "gutter" for the row labels (Audio/Emotion/FACS) so they stay in
        # view when the timeline canvas next to it is scrolled while zoomed in.
        self.timeline_gutter = tk.Canvas(tl_body, width=LANE_X, height=TIMELINE_H, bg=PANEL, highlightthickness=0)
        self.timeline_gutter.pack(side="left", fill="y")

        scroll_wrap = tk.Frame(tl_body, bg=PANEL)
        scroll_wrap.pack(side="left", fill="both", expand=True)
        self.timeline = tk.Canvas(scroll_wrap, width=LANE_W + 90, height=TIMELINE_H, bg=PANEL, highlightthickness=0)
        self.timeline_hscroll = tk.Scrollbar(scroll_wrap, orient="horizontal", command=self.timeline.xview)
        self.timeline.configure(xscrollcommand=self.timeline_hscroll.set)
        self.timeline_hscroll.pack(side="bottom", fill="x")
        self.timeline.pack(fill="both", expand=True)
        self.timeline.bind("<Configure>", self._on_timeline_resize, add="+")
        self.timeline.bind("<Button-1>", self.on_timeline_click)
        self.timeline.bind("<B1-Motion>", self.on_timeline_drag)
        self.timeline.bind("<MouseWheel>", self._on_timeline_wheel)
        self.timeline.bind("<Button-3>", self._sel_start)       # right-drag: select a time range
        self.timeline.bind("<B3-Motion>", self._sel_drag)
        self.timeline.bind("<ButtonRelease-3>", self._sel_end)
        tl_head.place(in_=scroll_wrap, relx=1.0, x=-2, y=0, anchor="ne")
        tl_head.lift()

        self._draw_gutter()

    def _build_circumplex(self, parent):
        wrap = tk.Frame(parent, bg=PANEL, width=272, height=280,
                         highlightthickness=1, highlightbackground=LINE)
        wrap.pack(side="left", fill="y", padx=(10, 0))
        wrap.pack_propagate(False)

        tk.Label(wrap, text="Emotion", bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                  anchor="w").pack(fill="x", padx=10, pady=(10, 2))
        self.kf_label_var = tk.StringVar()
        tk.Label(wrap, textvariable=self.kf_label_var, bg=PANEL, fg=TEXT_DIM,
                  font=("Courier", 8), anchor="w").pack(fill="x", padx=10)

        # The plane is the square as before; the emotion names sit OUTSIDE it, in the canvas margin, so the plane
        # itself stays uncluttered.
        size, mx, my = 134, 42, 15         # square side, side margin, top/bottom margin (px)
        w_c, h_c = size + 2 * mx, size + 2 * my
        self.circ_size = size
        self.circ_radius = size / 2 - 8
        self.circ_cx, self.circ_cy = w_c / 2, h_c / 2
        pad = tk.Frame(wrap, bg=PANEL)
        pad.pack(pady=0)

        def nudge_btn(text, dv, da, row, col):
            tk.Button(pad, text=text, width=2, command=lambda: self._nudge(dv, da), repeatdelay=400,
                      repeatinterval=90, bg=PANEL2, fg=TEXT, relief="flat", bd=0, padx=0, pady=0,
                      font=("Helvetica", 8)).grid(row=row, column=col)
        nudge_btn("▲", 0.0, NUDGE_STEP, 0, 1)
        nudge_btn("◀", -NUDGE_STEP, 0.0, 1, 0)
        nudge_btn("▶", NUDGE_STEP, 0.0, 1, 2)
        nudge_btn("▼", 0.0, -NUDGE_STEP, 2, 1)
        self.circ_canvas = tk.Canvas(pad, width=w_c, height=h_c, bg=PANEL, highlightthickness=0)
        self.circ_canvas.grid(row=1, column=1, padx=2, pady=0)
        cx, cy, half = self.circ_cx, self.circ_cy, size / 2
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
        self.circ_canvas.create_rectangle(x0, y0, x1, y1, fill="#fafafa", outline=LINE)
        self.circ_canvas.create_line(cx, y0, cx, y1, fill=LINE)
        self.circ_canvas.create_line(x0, cy, x1, cy, fill=LINE)
        # The names outside the square, evenly spaced around it in the circumplex order (anticlockwise from
        # "pleased", just above the right end of the valence axis): 12 places a third of a side apart, the
        # corners included - so each corner holds the 45-degree emotion (happy, angry, bored, peaceful).
        # Font size in pixels (negative), so screen scaling can't make the words bigger and collide.
        import tkinter.font as tkfont
        name_font = tkfont.Font(family="Helvetica", size=-8)
        self._circ_name_font = name_font  # keep a reference (Tk drops unreferenced named fonts)
        g = 3  # gap between the square and a word
        f1, f2 = size / 3, 2 * size / 3
        places = [  # (x, y, anchor) - right side going up, top going left, left going down, bottom going right
            (x1 + g, y1 - f2, "w"), (x1 + g, y0 - g, "sw"), (x0 + f2, y0 - g, "s"), (x0 + f1, y0 - g, "s"),
            (x0 - g, y0 - g, "se"), (x0 - g, y0 + f1, "e"), (x0 - g, y0 + f2, "e"), (x0 - g, y1 + g, "ne"),
            (x0 + f1, y1 + g, "n"), (x0 + f2, y1 + g, "n"), (x1 + g, y1 + g, "nw"), (x1 + g, y1 - f1, "w")]
        for (name, _deg), (tx, ty, anchor) in zip(_EMOTION_RING, places):
            self.circ_canvas.create_text(tx, ty, text=name, anchor=anchor, fill="#5e5e66", font=name_font)

        # Read-only reference guesses (voice/text/face) drawn underneath so the
        # editable "final" dot, drawn last, stays on top and remains the easy
        # click target.
        # Solid dots in each guess's colour (a white rim keeps overlapping dots separable). Being
        # filled also makes the whole dot - not just its outline - register <Enter>/<Leave> for the
        # hover-dim effect.
        self.circ_dot_voice = self.circ_canvas.create_oval(-20, -20, -8, -8, fill=VOICE_EMO_C,
                                                             outline="#ffffff", width=2)
        self.circ_dot_text = self.circ_canvas.create_oval(-20, -20, -8, -8, fill=TEXT_EMO_C,
                                                            outline="#ffffff", width=2)
        self.circ_dot_face = self.circ_canvas.create_oval(-20, -20, -8, -8, fill=FACE_EMO_C,
                                                            outline="#ffffff", width=2)
        self.circ_dot_model = self.circ_canvas.create_oval(-20, -20, -8, -8, fill=MODEL_EMO_C,
                                                             outline="#ffffff", width=2)
        self.circ_dot_facs = self.circ_canvas.create_oval(-20, -20, -8, -8, fill=FACS_EMO_C,
                                                            outline="#ffffff", width=2)
        self.circ_dot = self.circ_canvas.create_oval(0, 0, 14, 14, fill=EMOTION_C,
                                                       outline="#0d0e12", width=2)
        self.circ_canvas.tag_bind(self.circ_dot, "<B1-Motion>", self.drag_circumplex_dot)
        self.circ_canvas.bind("<Button-1>", self.click_circumplex)
        self.circ_canvas.bind("<Button-3>", self._circ_move_group)    # right click: move the selection's centre here
        self.circ_canvas.bind("<B3-Motion>", self._circ_move_group)

        # Hovering a guess's own dot on the pad dims the *other* guesses and
        # (for text) highlights whatever word was being said at the current
        # playhead time - same effect as hovering that guess's dots on the
        # timeline (see _draw_reference_track), just for "right now" instead
        # of a specific point earlier/later in the clip.
        self.circ_canvas.tag_bind(self.circ_dot_voice, "<Enter>", lambda e: self._on_guess_hover("voice"))
        self.circ_canvas.tag_bind(self.circ_dot_voice, "<Leave>", lambda e: self._on_guess_hover_end())
        self.circ_canvas.tag_bind(self.circ_dot_text, "<Enter>", lambda e: self._on_guess_hover("text"))
        self.circ_canvas.tag_bind(self.circ_dot_text, "<Leave>", lambda e: self._on_guess_hover_end())
        self.circ_canvas.tag_bind(self.circ_dot_face, "<Enter>", lambda e: self._on_guess_hover("face"))
        self.circ_canvas.tag_bind(self.circ_dot_face, "<Leave>", lambda e: self._on_guess_hover_end())
        self.circ_canvas.tag_bind(self.circ_dot_model, "<Enter>", lambda e: self._on_guess_hover("model"))
        self.circ_canvas.tag_bind(self.circ_dot_model, "<Leave>", lambda e: self._on_guess_hover_end())
        self.circ_canvas.tag_bind(self.circ_dot_facs, "<Enter>", lambda e: self._on_guess_hover("facs"))
        self.circ_canvas.tag_bind(self.circ_dot_facs, "<Leave>", lambda e: self._on_guess_hover_end())

        self.va_readout_var = tk.StringVar()
        tk.Label(wrap, textvariable=self.va_readout_var, bg=PANEL, fg=TEXT_DIM,
                  font=("Courier", 8)).pack()

        legend = tk.Frame(wrap, bg=PANEL)
        legend.pack(pady=(0, 8))
        for color, label in [(EMOTION_C, "final"), (VOICE_EMO_C, "voice"),
                              (TEXT_EMO_C, "text"), (FACE_EMO_C, "face"), (FACS_EMO_C, "facs"), (MODEL_EMO_C, "model")]:
            swatch = tk.Canvas(legend, width=8, height=8, bg=PANEL, highlightthickness=0)
            swatch.create_oval(0, 0, 8, 8, fill=color, outline="")
            swatch.pack(side="left", padx=(6 if label != "final" else 0, 2))
            word = tk.Label(legend, text=label, bg=PANEL, fg=TEXT_DIM, font=("Helvetica", 7))
            word.pack(side="left")
            # Hovering the legend word itself (not just its dot) dims the other
            # two guesses too - same effect, just a bigger/easier hover target.
            # "final" isn't one of the three guesses, so it doesn't dim anything.
            if label != "final":
                for widget in (swatch, word):
                    widget.bind("<Enter>", lambda e, w=label: self._on_guess_hover(w))
                    widget.bind("<Leave>", lambda e: self._on_guess_hover_end())

    def _match_source(self, which):
        """(keyframes, lookup) of a guess, or None when that guess isn't there. The face guess stays available
        in Model face mode when a video is loaded (it is only hidden from view there)."""
        kfs = {"voice": self.voice_keyframes, "text": self.text_keyframes,
               "face": self.face_keyframes, "facs": getattr(self, "facs_keyframes", []),
               "model": self.model_keyframes}.get(which)
        if not kfs:
            return None
        return kfs, (_active_span_kf if which == "text" else _interp_kf)

    def _match_guess(self, which):
        """Sets the selected points (the range selected with right-drag, else the current point) to the value
        of this guess at each point's own time. One undo step."""
        src = self._match_source(which)
        if not src or not self.keyframes:
            return
        kfs, lookup = src
        idxs = self._sel_indices() or [self.selected_kf]
        old = {i: self._kf_state(self.keyframes[i]) for i in idxs}
        n = 0
        for i in idxs:
            g = lookup(kfs, self.keyframes[i]["t"])
            if g is None:
                continue
            k = self.keyframes[i]
            k["v"], k["a"] = float(g["v"]), float(g["a"])
            k.pop("confidence", None)
            n += 1
        if not n:
            return
        new = {i: self._kf_state(self.keyframes[i]) for i in idxs}
        self._record(("mass", tuple(idxs)), old, new, self._set_mass_state)
        self._after_mass_edit()
        self.status_var.set(f"Matched {n} point(s) to the {which} guess.")

    def _update_match_buttons(self):
        for which, btn in getattr(self, "match_btns", {}).items():
            btn.configure(state="normal" if (self.keyframes and self._match_source(which)) else "disabled")

    def _update_circumplex(self):
        self._face_follow_emotion()  # Model face: emotion edits change the face straight away
        if not self.keyframes:
            self.circ_canvas.coords(self.circ_dot, -20, -20, -6, -6)  # park off-canvas - nothing to show
            self.kf_label_var.set("no emotion data")
            self.va_readout_var.set("")
        else:
            k = self.keyframes[self.selected_kf]
            x = self.circ_cx + k["v"] * self.circ_radius
            y = self.circ_cy - k["a"] * self.circ_radius
            self.circ_canvas.coords(self.circ_dot, x - 7, y - 7, x + 7, y + 7)
            conf_txt = f" (conf {k['confidence']:.2f})" if "confidence" in k else " (corrected)"
            n_sel = len(self._sel_indices())
            self.kf_label_var.set(f"{n_sel} selected" if n_sel else f"editing @ {k['t']:.1f}s{conf_txt}")
            self.va_readout_var.set(f"v {k['v']:.2f}  a {k['a']:.2f}")
        self._update_reference_dots()
        self._update_match_buttons()

    def _update_reference_dots(self):
        """Positions the read-only voice/text/face guess markers at the playhead. Voice/face
        interpolate smoothly between their two bracketing samples (see _interp_kf), since they're
        sampled on the window/hop grid and there's no natural "this guess ends exactly here" point.
        Text instead holds steady for its whole word span (see _active_span_kf) - it shouldn't glide
        toward the next, often very different, word's guess while that word hasn't been said yet."""
        c = self.circ_size / 2
        for dot, keyframes, lookup in [(self.circ_dot_voice, self.voice_keyframes, _interp_kf),
                                        (self.circ_dot_text, self.text_keyframes, _active_span_kf),
                                        (self.circ_dot_face, self.face_keyframes, _interp_kf),
                                        (self.circ_dot_model, self.model_keyframes, _interp_kf),
                                        (self.circ_dot_facs, getattr(self, "facs_keyframes", []), _interp_kf)]:
            k = lookup(keyframes, self.cur)
            if k is None:
                self.circ_canvas.coords(dot, -20, -20, -8, -8)
            else:
                x = self.circ_cx + k["v"] * self.circ_radius
                y = self.circ_cy - k["a"] * self.circ_radius
                self.circ_canvas.coords(dot, x - 5, y - 5, x + 5, y + 5)

    # ------------------------------------------------------- guess hover/dim
    def _on_guess_hover(self, which, k=None):
        """
        Hovering one of the voice/text/face guess dots (on the pad or on the
        timeline) dims the *other* two, so it's easy to tell which dot is
        which without squinting at the legend. `which` is "voice"/"text"/
        "face"; the "final" (editable) dot is never dimmed, since it's the
        practitioner's own reference point for comparison.

        For "text" specifically, also highlights the transcript word that
        was being said at that guess's time (k["t"] if hovering a specific
        timeline dot, otherwise the current playhead time) - see
        _active_word_index_at() for how long a word stays "active".
        """
        self._dim_guesses(exclude=which)
        self._hovering_text = which == "text"
        if which == "text":
            t = k["t"] if k is not None else self.cur
            self._highlight_word(self._active_word_index_at(t))

    def _on_diff_hover(self, key):
        """Hovering a Difference line (or its label): its guess is picked out everywhere, the rest grey out."""
        self._dim_guesses(exclude={"emo_voice": "voice", "emo_face": "face", "emo_model": "model",
                                   "facs": "facs"}.get(key, key))  # unfamiliar lines: their own key

    def _on_guess_hover_end(self):
        self._dim_guesses(exclude=None)
        self._hovering_text = False
        self._highlight_word(self._active_word_index_at(self.cur))

    def _dim_guesses(self, exclude):
        """Fades every voice/text/face guess dot (timeline + circumplex) to
        GUESS_DIM_C except the one named in `exclude`; exclude=None restores
        every dot to its normal color."""
        tracks = {
            "voice": (VOICE_EMO_C, "voice_pt", self.circ_dot_voice),
            "text": (TEXT_EMO_C, "txt_pt", self.circ_dot_text),
            "face": (FACE_EMO_C, "face_pt", self.circ_dot_face),
            "model": (MODEL_EMO_C, "model_pt", self.circ_dot_model),
            "facs": (FACS_EMO_C, "facs_pt", self.circ_dot_facs),
        }
        for name, (color, tag, circ_item) in tracks.items():
            active = exclude is None or name == exclude
            c = color if active else GUESS_DIM_C
            self.timeline.itemconfig(tag, fill=c)
            self.circ_canvas.itemconfig(circ_item, fill=c)
        # The Difference row's lines follow: the hovered guess's line stays (thicker), the others grey out.
        # Text has no line of its own; the face-values line is picked out by hovering it.
        keep = {"voice": "emo_voice", "face": "emo_face", "model": "emo_model", "facs": "facs"}.get(exclude, exclude)
        for key, color in (("facs", DIFF_FACS_C), ("emo_voice", VOICE_EMO_C), ("emo_face", FACE_EMO_C),
                           ("emo_model", MODEL_EMO_C), ("unf_emo", DIFF_UNF_EMO_C), ("unf_face", DIFF_UNF_FACE_C)):
            active = exclude is None or key == keep
            self.timeline.itemconfig(f"diff_{key}", fill=color if active else GUESS_DIM_C)
            for item in self.timeline.find_withtag(f"diff_{key}"):
                if self.timeline.type(item) == "line":
                    self.timeline.itemconfig(item, width=2.5 if (active and exclude is not None) else 1.5)
            if active and exclude is not None:
                self.timeline.tag_raise(f"diff_{key}")
        # The big editable (orange) dot fades too while a guess is hovered, so the guess stands alone.
        if exclude is None:
            self.circ_canvas.itemconfig(self.circ_dot, fill=EMOTION_C, outline="#0d0e12")
            for _, _, circ_item in tracks.values():  # normal stacking again: the editable dot on top
                self.circ_canvas.tag_raise(circ_item)
            self.circ_canvas.tag_raise(self.circ_dot)
        else:
            self.circ_canvas.itemconfig(self.circ_dot, fill=GUESS_DIM_C, outline="#bdbdc4")
            # the hovered guess is drawn above everything, so a dot sitting on top of it can't hide it
            if exclude in tracks:
                self.circ_canvas.tag_raise(tracks[exclude][2])

    def _active_word_index_at(self, t):
        """
        Index into self.transcript["words"] of the word considered "active"
        at time t: the last word whose own start is <= t. This deliberately
        keeps a word "active" for the rest of its own span *and* through any
        trailing pause until the next word begins, rather than only for its
        own (often sub-second) duration - so hovering a guess near the end
        of a word, or in a short gap right after it, still highlights that
        word instead of highlighting nothing or flickering to blank.

        Returns None if there's no transcript/words yet, or t is before the
        first word starts.
        """
        if not self.transcript:
            return None
        words = self.transcript.get("words") or []
        idx = None
        for i, w in enumerate(words):
            if w["start"] <= t:
                idx = i
            else:
                break
        return idx

    def _highlight_word(self, word_idx):
        """Highlights the given word (by index into self.transcript["words"])
        in the transcript Text box - used while hovering a text-emotion guess.
        word_idx=None just clears the highlight. Finds the word's character
        span by searching the displayed text for each word in order from the
        start, so a repeated word (e.g. "the") still resolves to the right
        occurrence rather than always the first one."""
        self.transcript_text.tag_remove("word_hi", "1.0", "end")
        if word_idx is None or not self.transcript:
            return
        words = self.transcript.get("words") or []
        if not (0 <= word_idx < len(words)):
            return
        cursor = "1.0"
        for i, w in enumerate(words):
            found = self.transcript_text.search(w["word"], cursor, stopindex="end")
            if not found:
                continue  # edited transcript text may no longer contain every original word verbatim
            end_pos = f"{found}+{len(w['word'])}c"
            if i == word_idx:
                self.transcript_text.tag_add("word_hi", found, end_pos)
                self.transcript_text.see(found)
                return
            cursor = end_pos

    # ------------------------------------------------------------ undo / redo
    HISTORY_MAX = 50

    @staticmethod
    def _kf_state(k):
        return {key: k.get(key) for key in ("v", "a", "confidence", "rhubarb")}

    def _set_kf_state(self, idx, state):
        k = self.keyframes[idx]
        for key, val in state.items():
            if val is None:
                k.pop(key, None)
            else:
                k[key] = val
        self.selected_kf = idx
        self._jump_to(k["t"])
        self._update_circumplex()
        self.timeline.delete("emotion_track")
        self._draw_emotion_track()
        self._refresh_sliders()
        self._update_playhead()
        self._send_to_unity()

    def _set_face_value(self, name, i, value):
        pts = self.facs_curves.get(name)
        if not pts or i >= len(pts):
            return
        pts[i][1] = value
        self._face_cache = None
        self._jump_to(pts[i][0])
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()
        self._refresh_sliders()
        self._send_to_unity()

    def _history_ctx(self):
        """What the undo steps refer to: the emotion points, the model's predicted face, the captured face
        and the mode. If any of these was replaced (a take loaded, extraction re-run, the face predicted
        again, Model face switched), old steps no longer fit and the history is cleared."""
        pf = getattr(self, "pred_face", None)
        return (id(self.keyframes), id(pf[2]) if pf is not None else None, id(self.facs_curves), self._model_mode())

    def _record(self, key, old, new, apply):
        """Adds an undo step. Edits to the same thing within 0.6 s (one drag) merge into one step."""
        if old == new:
            return
        now = time.perf_counter()
        ctx = self._history_ctx()
        if self._undo and self._undo[-1].get("ctx") != ctx:
            self._undo.clear()
        if self._undo and self._undo[-1]["key"] == key and now - self._undo[-1]["t"] < 0.6:
            self._undo[-1]["new"], self._undo[-1]["t"] = new, now
        else:
            self._undo.append({"key": key, "old": old, "new": new, "apply": apply, "t": now, "ctx": ctx})
            del self._undo[:-self.HISTORY_MAX]
        self._redo.clear()
        self._update_undo_buttons()

    def _jump_to(self, t):
        """Moves the playhead to time t (used by undo/redo, so the change is in view)."""
        if self.playing:
            self.toggle_play()
        self.cur = max(0.0, min(float(t), self.duration or float(t)))
        self.selected_kf = _nearest_kf_index(self.keyframes, self.cur) if self.keyframes else 0
        self._render_video_at(self.cur)
        self._update_playhead()

    def _clear_history(self):
        self._undo, self._redo = [], []
        self._update_undo_buttons()

    def _update_undo_buttons(self):
        if hasattr(self, "undo_btn"):
            self.undo_btn.configure(state="normal" if self._undo else "disabled")
            self.redo_btn.configure(state="normal" if self._redo else "disabled")

    def _history_stale(self, stack):
        if stack and stack[-1].get("ctx") != self._history_ctx():
            self._clear_history()
            self.status_var.set("Undo history was cleared: the take, the prediction or the mode changed since.")
            return True
        return False

    def undo(self, event=None):
        if isinstance(self.focus_get(), (tk.Text, tk.Entry)):
            return
        if self._history_stale(self._undo):
            return
        if self._undo:
            e = self._undo.pop()
            e["apply"](e["old"])
            self._redo.append(e)
            self.status_var.set(f"Undone ({len(self._undo)} left)")
        self._update_undo_buttons()

    def redo(self, event=None):
        if isinstance(self.focus_get(), (tk.Text, tk.Entry)):
            return
        if self._history_stale(self._redo):
            return
        if self._redo:
            e = self._redo.pop()
            e["apply"](e["new"])
            e["t"] = 0.0  # never merge a later edit into a redone step
            self._undo.append(e)
            self.status_var.set(f"Redone ({len(self._redo)} more)")
        self._update_undo_buttons()

    # ---- mass edit: a time range selected with right-drag on the timeline
    def _sel_indices(self):
        if not self.sel or not self.keyframes:
            return []
        t0, t1 = self.sel
        return [i for i, k in enumerate(self.keyframes) if t0 <= k["t"] <= t1]

    def _set_mass_state(self, states):
        for i, st in states.items():
            if i >= len(self.keyframes):
                continue
            k = self.keyframes[i]
            for key, val in st.items():
                if val is None:
                    k.pop(key, None)
                else:
                    k[key] = val
        idxs = [i for i in states if i < len(self.keyframes)]
        if idxs and not any(abs(self.keyframes[i]["t"] - self.cur) < 1e-6 for i in idxs):
            self._jump_to(self.keyframes[min(idxs)]["t"])
        self._after_mass_edit()

    def _after_mass_edit(self):
        self._update_circumplex()
        self.timeline.delete("emotion_track")
        self._draw_emotion_track()
        self._refresh_sliders()
        self._update_playhead()
        self._send_to_unity()

    def _mass_apply(self, fn, idxs):
        """Applies fn(v, a) -> (v, a) to every keyframe in idxs as one undo step."""
        old = {i: self._kf_state(self.keyframes[i]) for i in idxs}
        for i in idxs:
            k = self.keyframes[i]
            k["v"], k["a"] = (max(-1.0, min(1.0, x)) for x in fn(k["v"], k["a"]))
            k.pop("confidence", None)  # human-corrected now
        new = {i: self._kf_state(self.keyframes[i]) for i in idxs}
        self._record(("mass", tuple(idxs)), old, new, self._set_mass_state)
        self._after_mass_edit()

    def _nudge(self, dv, da):
        """The four buttons round the pad: shift the selected points (or the current one) toward a side."""
        if not self.keyframes:
            return
        idxs = self._sel_indices() or [self.selected_kf]
        self._mass_apply(lambda v, a: (v + dv, a + da), idxs)

    def _circ_move_group(self, event):
        """Right click / drag on the pad: move the selection's centre to that spot, keeping the points'
        positions relative to each other. With nothing selected it moves the current point."""
        if not self.keyframes:
            return
        c = self.circ_size / 2
        v = max(-1.0, min(1.0, (event.x - self.circ_cx) / self.circ_radius))
        a = max(-1.0, min(1.0, -(event.y - self.circ_cy) / self.circ_radius))
        idxs = self._sel_indices() or [self.selected_kf]
        cv = sum(self.keyframes[i]["v"] for i in idxs) / len(idxs)
        ca = sum(self.keyframes[i]["a"] for i in idxs) / len(idxs)
        self._mass_apply(lambda v0, a0: (v0 + (v - cv), a0 + (a - ca)), idxs)

    def _apply_va(self, v, a):
        if not self.keyframes:
            return
        idxs = self._sel_indices()
        if idxs:  # a selection: left click / drag sets every selected point to this spot
            self._mass_apply(lambda v0, a0: (v, a), idxs)
            return
        idx = self.selected_kf
        k = self.keyframes[idx]
        old = self._kf_state(k)
        k["v"], k["a"] = v, a
        k.pop("confidence", None)  # human-corrected now, no longer just a guess
        self._record(("kf", idx), old, self._kf_state(k), lambda st, i=idx: self._set_kf_state(i, st))
        self._update_circumplex()
        self.timeline.delete("emotion_track")
        self._draw_emotion_track()
        self._update_playhead()

    def drag_circumplex_dot(self, event):
        if not self.keyframes:
            return
        c = self.circ_size / 2
        v = max(-1.0, min(1.0, (event.x - self.circ_cx) / self.circ_radius))
        a = max(-1.0, min(1.0, -(event.y - self.circ_cy) / self.circ_radius))
        self._apply_va(v, a)

    def click_circumplex(self, event):
        # clicking anywhere on the pad (not just the dot) jumps the dot there too
        self.drag_circumplex_dot(event)

    def _sync_selected_keyframe(self):
        """
        Keeps self.selected_kf - the final-curve keyframe the circumplex dot
        shows/edits - in sync with self.cur (the nearest keyframe to the
        current playhead time). Called from _update_playhead(), i.e. on
        every click, scrub, or playback tick.

        Previously selected_kf only changed when a diamond on the timeline
        was clicked directly, so scrubbing or clicking anywhere else left
        the circumplex's editable dot showing whatever was last explicitly
        selected - visibly "stuck" instead of following the playhead. The
        emotion-lane redraw (to move the selection ring) only happens when
        the selected index actually changes, not on every tick, so this
        stays cheap during playback.
        """
        idx = _nearest_kf_index(self.keyframes, self.cur)
        if idx is not None and idx != self.selected_kf:
            self.selected_kf = idx
            self._place_selection_ring()  # just the ring moves; redrawing the whole row here was the slow part
            self._refresh_sliders()
        self._update_circumplex()

    # ------------------------------------------------------------ Unity link
    def _save_ticks(self):
        st = load_settings()
        st["send_unity"] = bool(self.send_unity_var.get())
        st["zero_rest"] = bool(self.zero_rest_var.get())
        st["send_head"] = bool(self.send_head_var.get())
        st["rhubarb_on"] = bool(self.rhubarb_on_var.get())
        st["rhubarb_strength"] = float(self.rhubarb_strength)
        st["boost"] = float(self.boost)
        st["brow_boost"] = float(self.brow_boost)
        try:
            save_settings(st)
        except OSError as e:
            print(f"[warn] could not save the ticks: {e}")

    def _restore_ticks(self):
        """Brings back the Unity ticks from the last run. Send to Unity starts straight away; it needs no
        loaded take (nothing is sent until there are face values)."""
        st = load_settings()
        self.zero_rest_var.set(bool(st["zero_rest"]))
        self.send_head_var.set(bool(st["send_head"]))
        self.rhubarb_on_var.set(bool(st["rhubarb_on"]))
        self._rhubarb_flag = bool(st["rhubarb_on"])
        self.rhubarb_strength = float(st["rhubarb_strength"])
        self.boost = float(st["boost"])
        self._boost_updating = True
        self.boost_scale.set(self.boost)
        self.after(100, lambda: setattr(self, "_boost_updating", False))  # Tk fires the slider callback late
        self.brow_boost = float(st.get("brow_boost", 2.0))
        self._brow_updating = True
        self.brow_scale.set(self.brow_boost)
        self.after(100, lambda: setattr(self, "_brow_updating", False))
        self._refresh_sliders()
        if st["send_unity"]:
            self.send_unity_var.set(True)
            try:
                self._unity_sender = self._new_sender()
                self._unity_sent = 0
                self.status_var.set(f"Sending to {self._send_target()}.")
            except OSError as e:
                self.send_unity_var.set(False)
                self.status_var.set(f"Sending not started: {e}")

    def _send_target(self):
        st = load_settings()
        return f"{st['send_ip']}:{st['send_port']}"

    def _new_sender(self):
        st = load_settings()
        return UnitySender(st["send_ip"], int(st["send_port"]))

    def _on_settings_saved(self, _settings):
        """A changed address takes effect at once: a running sender is replaced with one for the new address."""
        self.status_var.set("Settings saved.")
        self._update_model_info()
        if self._unity_sender is not None:
            try:
                self._unity_sender.close()
                self._unity_sender = self._new_sender()
                self.status_var.set(f"Settings saved. Sending to {self._send_target()}.")
            except OSError as e:
                self._unity_sender = None
                self.send_unity_var.set(False)
                self._save_ticks()
                self.status_var.set(f"Sending stopped: {e}")

    def _on_brow_boost(self, value):
        """Extra multiplier on the eyebrow blendshapes only (on top of Boost all), capped at 1."""
        if getattr(self, "_brow_updating", False):
            return
        self.brow_boost = float(value)
        self._update_pipeline_graph()
        self._send_to_unity()

    def _apply_boosts(self, values):
        """Output stage: Boost brows (brow blendshapes, capped at 1), then Boost all (every face value, head
        excluded)."""
        if values and self.brow_boost != 1.0:
            values = {n: (min(1.0, v * self.brow_boost) if n.startswith("brow") else v) for n, v in values.items()}
        if values and self.boost != 1.0:
            values = {n: (v if n in HEAD_NAMES else v * self.boost) for n, v in values.items()}
        return values

    def _on_boost(self, value):
        """Multiplies every face value that is sent (head values excluded)."""
        if self._boost_updating:
            return
        self.boost = float(value)
        self._update_pipeline_graph()
        self._send_to_unity()

    def _on_head_toggle(self):
        self._save_ticks()
        self._send_to_unity()

    def _on_unity_toggle(self):
        self._unity_toggle()
        self._save_ticks()

    def _unity_toggle(self):
        if self.send_unity_var.get():
            if not self.facs_curves and not (getattr(self, "pred_face", None) is not None and self.model_face_var.get()):
                self.send_unity_var.set(False)
                messagebox.showinfo("Send", "No face values loaded for this take.", parent=self)
                return
            try:
                self._unity_sender = self._new_sender()
            except OSError as e:
                self.send_unity_var.set(False)
                self.status_var.set(f"Could not start sending: {e}")
                return
            self._unity_sent = 0
            self._ensure_unity_loop()
            self.status_var.set(f"Sending to {self._send_target()}.")
            self._send_to_unity()
        else:
            if self._unity_sender:
                self._unity_sender.close()
                self._unity_sender = None
            self.status_var.set("Stopped sending.")

    def _fresh_key(self):
        st = load_settings()
        audio = self.args.audio
        mtime = os.path.getmtime(audio) if audio and os.path.exists(audio) else None
        return (audio, mtime, st["window_seconds"], st["hop_seconds"])

    def _fresh_valid(self):
        return self._fresh_voice is not None and self._fresh_voice["key"] == self._fresh_key()

    def _start_fresh_voice(self):
        """Analyses THIS take's sound from scratch (speech emotion + voice features, current Window/Hop
        settings) into a temp folder, ignoring every file from earlier runs. Then turns Model face on."""
        if self._fresh_busy:
            return
        if not (self.args.audio and os.path.exists(self.args.audio)):
            messagebox.showinfo("Model face", "No audio to analyse.", parent=self)
            return
        if not self._model_enabled():
            self.model_face_var.set(False)
            messagebox.showinfo("Model face", "Model is off. Tick \"Use model\" first.", parent=self)
            return
        if not os.path.exists(self._model_file()):
            messagebox.showinfo("Model face", "No model yet. Train one first.", parent=self)
            return
        self._fresh_busy = True
        key = self._fresh_key()
        self.status_var.set("Model face: analysing audio...")
        self._bg_thread(target=self._fresh_voice_worker, args=(key,), daemon=True).start()

    def _fresh_voice_worker(self, key):
        try:
            import tempfile
            from ..audio_features.opensmile_features import extract_features
            from ..emotion.speech_emotion import analyze_windows
            from ..io import load_emotion_csv, save_audio_features_csv, save_emotion_curve_csv
            audio, _, window, hop = key
            tmp = tempfile.mkdtemp(prefix="facepipeline_fresh_")
            ser_path = os.path.join(tmp, "emotion_curve.csv")
            save_emotion_curve_csv(Path(ser_path), analyze_windows(audio, window_seconds=window, hop_seconds=hop))
            rows, names = extract_features(audio, window_seconds=window, hop_seconds=hop)
            feat_path = os.path.join(tmp, "audio_features.csv")
            save_audio_features_csv(feat_path, rows, names)
            st = load_settings()
            transcript, text_rows = None, []
            if not st.get("skip_text_emotion") and st.get("transcribe", True):
                try:  # the words are read from this audio only (never a saved transcript)
                    self.after(0, self.status_var.set, "Model face: transcribing...")
                    transcript = transcribe_or_align(audio, model_size=st["whisper_model"])
                    text_rows = text_emotion.analyze_words(transcript, nrc_vad_lexicon_path=st.get("nrc_vad_lexicon_path"))
                except Exception as e:  # no transcript = no text nudge; the rest still works
                    print(f"[warn] Model face: transcription failed ({e}) - continuing without text")
                    transcript, text_rows = None, []
            face_rows = None
            video = self.args.video
            if video and os.path.exists(video) and not st.get("skip_face_emotion") and not self.face_keyframes:
                try:  # a video that was opened as plain media has no face guess yet; read it (for "match value" only)
                    from ..emotion import face_emotion
                    self.after(0, self.status_var.set, "Model face: reading the video's face guess...")
                    face_rows = face_emotion.analyze_windows(video, window_seconds=window, hop_seconds=hop,
                                                              sample_fps=st["face_sample_fps"],
                                                              model_name=st["hsemotion_model"])
                except Exception as e:
                    print(f"[warn] Model face: face guess from the video failed ({e})")
            cues = []
            exe = st.get("rhubarb_exe")
            if self._rhubarb_flag and exe and os.path.exists(exe):
                try:
                    self.after(0, self.status_var.set, "Model face: running Rhubarb...")
                    cues = rhubarb.run_rhubarb(audio, exe, os.path.join(tmp, "rhubarb.json"),
                                               dialog_text=(transcript or {}).get("text"))
                except Exception as e:
                    print(f"[warn] Model face: Rhubarb failed ({e}) - continuing without it")
            result = {"key": key, "features_csv": feat_path, "ser_keyframes": load_emotion_csv(ser_path),
                      "transcript": transcript, "text_rows": text_rows, "rhubarb_cues": cues,
                      "face_rows": face_rows}
        except Exception as e:
            self.after(0, self._fresh_voice_done, None, str(e))
            return
        self.after(0, self._fresh_voice_done, result, None)

    def _fresh_voice_done(self, result, err):
        self._fresh_busy = False
        if err:
            self.status_var.set(f"Model face failed: {err}")
            return
        if result["key"] != self._fresh_key():  # a different take was loaded meanwhile
            self.status_var.set("Take changed during analysis. Tick Model face again.")
            return
        self._fresh_voice = result
        self.voice_keyframes = result["ser_keyframes"]
        self.has_voice_emotion = bool(self.voice_keyframes)
        if result.get("transcript") is not None and self.transcript is None:
            # nothing in the panel yet: show the fresh transcript (a transcript already in the panel,
            # possibly hand-corrected, is left alone - Re-align to audio updates the model from it)
            self.transcript = result["transcript"]
            self.text_keyframes = _keyframes_from_va_rows(result["text_rows"])
            self.has_text_emotion = bool(self.text_keyframes)
            self._update_info_labels()
        if result.get("rhubarb_cues"):
            self.rhubarb_cues = result["rhubarb_cues"]
        if result.get("face_rows") and not self.face_keyframes:
            self.face_keyframes = _keyframes_from_va_rows(result["face_rows"])  # hidden in Model face; "match value" uses it
            self.has_face_emotion = True
        self._recompute_model_emotion_fresh()
        if not self.keyframes:
            self._seed_final_keyframes()
        self.model_face_var.set(True)
        if not self._predict_face():
            self.model_face_var.set(False)
        self._after_model_mode_change()

    def _recompute_model_emotion_fresh(self):
        """The emotion KNN's guess for the fresh (audio-only) analysis: voice features + speech-emotion
        guess + the fresh text-emotion rows."""
        fr = self._fresh_voice
        if not self._model_enabled():
            self.model_keyframes = []
            return
        try:
            from ..models.personalized_knn import emotion_keyframes_for_audio
            if getattr(self, "_knn_model", None) is None:
                self._load_model_object()
            self.model_keyframes = emotion_keyframes_for_audio(self._knn_model, fr["features_csv"],
                                                               fr["ser_keyframes"], fr.get("text_rows"))
        except Exception as e:
            print(f"[warn] model emotion unavailable: {e}")
            self.model_keyframes = []

    def _load_model_object(self):
        from ..models.personalized_knn import PersonalizedKNN
        path = self._model_file()
        self._knn_model = PersonalizedKNN.load(path)
        self._knn_model_mtime = os.path.getmtime(path)

    def _predict_face(self, quiet=False):
        """Runs the trained model on this take's sound, using ONLY the fresh voice analysis made from
        the audio (never files from earlier runs, never the video), and stores the predicted
        blendshapes per window in self.pred_face = (times, names, values[names x windows])."""
        self.pred_face = None
        try:
            path = self._model_file()
            if not os.path.exists(path):
                raise RuntimeError("no trained model yet")
            if not self._fresh_valid():
                raise RuntimeError("audio not analysed yet")
            if getattr(self, "_knn_model", None) is None or getattr(self, "_knn_model_mtime", None) != os.path.getmtime(path):
                self._load_model_object()
            meta = getattr(self._knn_model, "meta", None) or {}
            st = load_settings()
            if meta and (meta["window"], meta["hop"]) != (st["window_seconds"], st["hop_seconds"]):
                raise RuntimeError(
                    f"model uses window {meta['window']}s / hop {meta['hop']}s, settings say "
                    f"{st['window_seconds']}s / {st['hop_seconds']}s. Match them or retrain.")
            from ..models.personalized_knn import predict_face_for_audio
            res = predict_face_for_audio(self._knn_model, self._fresh_voice["features_csv"],
                                         self._fresh_voice["ser_keyframes"], self._fresh_voice.get("text_rows"))
            if res is None:
                raise RuntimeError("model doesn't match this audio's features")
            mids, names, P, _ = res
            self.pred_face = (np.asarray(mids), list(names), np.array(P).T.copy())
            self._pred_orig = self.pred_face[2].copy()
            # Keep the voice features per window, so the face can be predicted again from the final
            # emotion curve whenever it is edited (see _sync_face_to_emotion).
            from ..io import load_audio_features_csv
            _an, windows = load_audio_features_csv(self._fresh_voice["features_csv"])
            from ..models.personalized_knn import prepare_audio
            self._pred_X = prepare_audio(self._knn_model,
                                         [[w["features"][n] for n in self._knn_model.audio_names] for w in windows])
            self._pred_E = None
            self._pred_unf = None
            if len(self._pred_X) != len(mids):
                self._pred_X = None
            self.status_var.set(f"Model face ready ({P.shape[0]} windows).")
            return True
        except Exception as e:
            if not quiet:
                messagebox.showinfo("Model face", str(e), parent=self)
            self.status_var.set(f"Model face unavailable: {e}")
            return False

    def _sync_face_to_emotion(self):
        """Model face follows the final emotion curve: every window whose emotion changed since it was
        last predicted gets its face predicted again by the face model, from that window's voice features
        and the edited emotion. Face slider edits there are kept, as offsets on top of the new prediction.
        Returns True if anything changed."""
        if not self._model_mode() or getattr(self, "_pred_X", None) is None or not self.keyframes:
            return False
        model = getattr(self, "_knn_model", None)
        if model is None:
            return False
        times, names, vals = self.pred_face
        kfs = sorted(self.keyframes, key=lambda k: k["t"])
        kt = np.array([k["t"] for k in kfs], float)
        E = np.column_stack([np.interp(times, kt, [k["v"] for k in kfs]),
                             np.interp(times, kt, [k["a"] for k in kfs])])
        prev = getattr(self, "_pred_E", None)
        changed = np.ones(len(times), bool) if prev is None or prev.shape != E.shape \
            else np.any(np.abs(E - prev) > 1e-6, axis=1)
        self._pred_E = E
        if not changed.any():
            return False
        base = np.asarray(model.predict(self._pred_X[changed], E[changed]), float).T  # names x windows
        if hasattr(model, "unfamiliar") and getattr(model, "kind", "knn") == "gp":
            unf = getattr(self, "_pred_unf", None)
            if unf is None or len(unf) != len(times):
                unf, changed_u = np.zeros(len(times)), np.ones(len(times), bool)
            else:
                changed_u = changed
            unf[changed_u] = model.unfamiliar(self._pred_X[changed_u], E[changed_u])
            self._pred_unf = unf
        else:
            self._pred_unf = None
        orig = self._pred_orig if (self._pred_orig is not None and self._pred_orig.shape == vals.shape) else vals.copy()
        offsets = vals[:, changed] - orig[:, changed]
        vals[:, changed] = np.clip(base + offsets, 0.0, 1.0)
        orig[:, changed] = base
        self._pred_orig = orig
        return True

    def _face_follow_emotion(self):
        """After an emotion edit: update the model face, the FACS row, the sliders and the output."""
        if getattr(self, "_face_syncing", False):
            return
        self._face_syncing = True
        try:
            if self._sync_face_to_emotion():
                self.timeline.delete("facs_line", "facs_pt")
                self._draw_facs_track()
                self._refresh_sliders()
                self._send_to_unity()
        except Exception as e:
            self.status_var.set(f"Could not update the face from the emotion: {e}")
        finally:
            self._face_syncing = False

    # ------------------------------------------------------------ live mode
    def _on_close(self):
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
        try:
            self._stop_audio()
        except Exception:
            pass
        self.destroy()

    def _toggle_live(self):
        if self._live is not None:
            self._stop_live()
            return
        if not self._model_enabled():
            messagebox.showinfo("Go live", "Live needs a trained model: choose one and tick \"Use model\".", parent=self)
            return
        try:
            if getattr(self, "_knn_model", None) is None:
                self._load_model_object()
        except Exception as e:
            messagebox.showinfo("Go live", f"Could not load the model: {e}", parent=self)
            return
        meta = getattr(self._knn_model, "meta", None) or {}
        if not meta.get("window") or not meta.get("hop"):
            messagebox.showinfo("Go live", "This model doesn't say which window/hop it was trained with. Retrain it.",
                                parent=self)
            return
        self._live_dialog()

    def _live_dialog(self):
        """Asks for the camera, the audio input and whether to record, then starts."""
        win = tk.Toplevel(self)
        win.title("Go live")
        win.configure(bg=BG)
        win.transient(self)
        win.resizable(False, False)
        pad = dict(padx=14, pady=(8, 0), anchor="w")
        tk.Label(win, text="The model turns your voice into a face as you speak.", bg=BG, fg=TEXT,
                 font=("Helvetica", 9, "bold")).pack(**pad)
        import importlib.util
        has_tracker = importlib.util.find_spec("mediapipe") is not None  # not in the model-only install
        cam_var = tk.BooleanVar(value=has_tracker)
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=14, pady=(10, 0))
        tk.Checkbutton(row, text="Use the camera too (to compare with your real face)", variable=cam_var, bg=BG,
                       fg=TEXT, selectcolor=PANEL2, activebackground=BG,
                       state="normal" if has_tracker else "disabled").pack(side="left")
        if not has_tracker:
            tk.Label(row, text="(not installed)", bg=BG, fg=TEXT_DIM, font=("Helvetica", 8)).pack(side="left")
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=14, pady=(4, 0))
        tk.Label(row, text="Camera number", bg=BG, fg=TEXT_DIM).pack(side="left")
        cam_idx = tk.StringVar(value="0")
        tk.Entry(row, textvariable=cam_idx, width=4).pack(side="left", padx=(6, 0))
        # audio inputs (same list as the Record dialog)
        options = [("System default", None)]
        try:
            import sounddevice as sd
            for i, d in enumerate(sd.query_devices()):
                if d.get("max_input_channels", 0) > 0:
                    options.append((f"{i}: {d['name']}", i))
        except Exception as e:
            print(f"[warn] could not list audio inputs: {e}")
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=14, pady=(8, 0))
        tk.Label(row, text="Audio input", bg=BG, fg=TEXT_DIM).pack(side="left")
        dev_var = tk.StringVar(value=options[0][0])
        ttk.Combobox(row, textvariable=dev_var, values=[o[0] for o in options], state="readonly",
                     width=38).pack(side="left", padx=(6, 0))
        rec_var = tk.BooleanVar(value=True)
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=14, pady=(10, 0))
        tk.Checkbutton(row, text="Record the session as a take, named", variable=rec_var, bg=BG, fg=TEXT,
                       selectcolor=PANEL2, activebackground=BG).pack(side="left")
        name_var = tk.StringVar(value=unique_take_name("live_01"))
        tk.Entry(row, textvariable=name_var, width=16).pack(side="left", padx=(6, 0))
        st = load_settings()
        meta = self._knn_model.meta
        from ..live.live_session import live_delay_s
        tk.Label(win, text=(f"Window {meta['window']} s, hop {meta['hop']} s: the face trails your voice by about "
                            f"{live_delay_s(meta['window'], meta['hop']):.2f} s plus processing. The word-based "
                            f"emotion and Rhubarb are not used live."),
                 bg=BG, fg=TEXT_DIM, font=("Helvetica", 8), wraplength=420, justify="left").pack(**pad)
        btns = tk.Frame(win, bg=BG)
        btns.pack(fill="x", padx=14, pady=14)

        def start():
            try:
                cam = int(cam_idx.get().strip()) if cam_var.get() else None
            except ValueError:
                messagebox.showerror("Go live", "The camera number must be a whole number.", parent=win)
                return
            base = None
            if rec_var.get():
                name = name_var.get().strip()
                if not name:
                    messagebox.showerror("Go live", "Give the recording a name.", parent=win)
                    return
                base = os.path.join("recordings", unique_take_name(name))
            device = dict(options).get(dev_var.get())
            win.destroy()
            self._start_live(cam, device, base, st)

        tk.Button(btns, text="Cancel", command=win.destroy, bg=PANEL2, fg=TEXT, relief="flat", bd=0,
                  padx=10).pack(side="right", padx=(6, 0))
        tk.Button(btns, text="Start", command=start, bg=PANEL2, fg=TEXT, relief="flat", bd=0,
                  padx=10).pack(side="right")

    def _start_live(self, camera_index, device, record_base, st):
        from ..live.live_session import LiveSession
        if self.playing:
            self.toggle_play()
        meta = self._knn_model.meta
        self.status_var.set("Starting live (loading the voice models)...")
        self.update_idletasks()
        session = LiveSession(self._knn_model, meta["window"], meta["hop"], audio_device=device,
                              camera_index=camera_index, record_base=record_base,
                              hsemotion_model=st.get("hsemotion_model", "enet_b0_8_best_afew"),
                              face_sample_fps=st.get("face_sample_fps", 5.0))
        try:
            session.start()
        except Exception as e:
            messagebox.showinfo("Go live", f"Could not start: {e}", parent=self)
            self.status_var.set("Live not started.")
            return
        self._live = session
        self._live_last_frame = 0.0
        self.live_btn.configure(text="Stop live")
        # Live is always "model face from audio" (from the live sound): show that, and keep the tick fixed
        self._model_face_before_live = bool(self.model_face_var.get())
        self.model_face_var.set(True)
        self.model_face_check.configure(state="disabled", text="Model face (live, from your voice)")
        self._update_face_source_btn()
        self.status_var.set("Live.")
        self._live_tick()

    def _live_tick(self):
        s = self._live
        if s is None:
            return
        snap = s.snapshot()
        if snap["error"]:
            self._stop_live(error=snap["error"])
            return
        model_vals = s.face_values() or {}
        cam = snap["cam_values"]
        values = dict(cam) if (self._show_video_face and cam) else dict(model_vals)
        # output stages, as for a take (no Rhubarb live): zero resting face (the camera's first face), Boost all
        if values and self.zero_rest_var.get() and snap["cam_rest"]:
            for n, b in snap["cam_rest"].items():
                if n in values and not n.startswith(("eyeBlink", "eyeLook")):
                    values[n] = max(0.0, values[n] - b)
        values = self._apply_boosts(values)
        if values and self._sending():
            try:
                self._unity_sender.send(values, send_head=self.send_head_var.get())
                self._unity_sent += 1
            except Exception as e:
                self.status_var.set(f"Stopped sending: {e}")
                self.send_unity_var.set(False)
                self._unity_sender = None
        if values and self._face_view_open():
            shown = dict(values)
            if not self.send_head_var.get():
                for n in HEAD_NAMES:
                    shown.pop(n, None)
            self._face_view.show(shown)
        now = time.perf_counter()
        if now - self._live_last_frame > 1 / 15:  # the camera picture, ~15 times a second
            self._live_last_frame = now
            self._live_draw_video(snap)
        self._live_draw_emotion(snap)
        # live difference: model face vs camera face, model emotion vs the face guess
        lines = []
        if cam and model_vals:
            common = [n for n in model_vals if n in cam and n not in HEAD_NAMES]
            if common:
                lines.append(f"face (model vs camera) {np.mean([abs(model_vals[n] - cam[n]) for n in common]):.3f}")
        if snap["emotion"] and snap["face_va"]:
            d = math.hypot(snap["emotion"][0] - snap["face_va"][0], snap["emotion"][1] - snap["face_va"][1])
            lines.append(f"emotion vs face guess {d:.2f}")
        self.diff_var.set("live: " + (" · ".join(lines) if lines else "needs the camera"))
        bits = [f"LIVE {snap['elapsed']:.0f} s", f"processing {snap['proc_ms']:.0f} ms/window"]
        if s.camera_index is not None:
            bits.append(f"camera {snap['cam_fps']:.0f} fps")
        if snap.get("ser_error"):
            bits.append("voice emotion off (" + snap["ser_error"][:40] + ")")
        if s.record_base is not None:
            bits.append("recording")
        self.status_var.set(" · ".join(bits))
        self.after(33, self._live_tick)

    def _live_draw_video(self, snap):
        cw = max(self.video_canvas.winfo_width(), 100)
        ch = max(self.video_canvas.winfo_height(), 100)
        self.video_canvas.delete("frame")
        frame = snap["cam_frame"]
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            sc = min((cw - 4) / w, (ch - 4) / h)
            rgb = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))))
            self.video_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video_canvas.create_image(cw / 2, ch / 2, image=self.video_photo, tags=("frame",))
        else:
            self.video_canvas.create_text(cw / 2, ch / 2 - 10, text="LIVE (no camera)", fill=TEXT_FAINT,
                                          font=("Courier", 10), tags=("frame",))
        lvl = min(1.0, snap["level"] * 12)  # sound level bar along the bottom
        self.video_canvas.create_rectangle(8, ch - 14, 8 + (cw - 16) * lvl, ch - 8, fill="#2fb36b", outline="",
                                           tags=("frame",))
        self.video_canvas.create_text(8, 8, anchor="nw", text="LIVE", fill="#e0453a",
                                      font=("Helvetica", 10, "bold"), tags=("frame",))

    def _live_draw_emotion(self, snap):
        """Emotion plane while live: model emotion (pink), voice guess (green), camera face guess (blue)."""
        cx, cy, r = self.circ_cx, self.circ_cy, self.circ_radius

        def put(dot, va, rad=5):
            if va is None:
                self.circ_canvas.coords(dot, -20, -20, -8, -8)
            else:
                x, y = cx + va[0] * r, cy - va[1] * r
                self.circ_canvas.coords(dot, x - rad, y - rad, x + rad, y + rad)
        put(self.circ_dot_model, snap["emotion"], 6)
        put(self.circ_dot_voice, snap["voice_va"])
        put(self.circ_dot_face, snap["face_va"])
        put(self.circ_dot_text, None)
        put(self.circ_dot, None)
        e = snap["emotion"]
        self.emotion_var.set(f"live: {_emotion_name(*e)}  ({e[0]:.2f}, {e[1]:.2f})" if e else "live: waiting...")
        vv = snap["voice_va"]
        self.voice_guess_var.set(f"voice: {snap['voice_label']} ({vv[0]:.2f},{vv[1]:.2f})")
        self.text_guess_var.set("text: - (not used live)")
        fv = snap["face_va"]
        self.face_guess_var.set(f"face: {snap['face_label'] or ''} ({fv[0]:.2f},{fv[1]:.2f})" if fv else "face: -")
        self.facs_guess_var.set("facs: - (not live)")
        self.model_guess_var.set(f"model: ({e[0]:.2f},{e[1]:.2f})" if e else "model: -")

    def _stop_live(self, error=None):
        s, self._live = self._live, None
        if s is None:
            return
        self.live_btn.configure(text="Go live", state="disabled")
        self.status_var.set("Stopping live...")

        def worker():
            try:
                video, wav = s.stop()
            except Exception as e:
                video, wav = None, None
                print(f"[warn] live stop: {e}")
            self.after(0, self._live_stopped, video, wav, error)
        threading.Thread(target=worker, daemon=True).start()

    def _live_stopped(self, video, wav, error):
        self.live_btn.configure(state="normal")
        self.model_face_check.configure(state="normal", text="Model face (from audio)")
        # back to what the loaded take had (Model face only stays on if the take has a prediction)
        self.model_face_var.set(bool(getattr(self, "_model_face_before_live", False))
                                and getattr(self, "pred_face", None) is not None)
        self._update_face_source_btn()
        self._render_video_at(self.cur)
        self._update_circumplex()
        self._update_playhead()
        msg = f"Live stopped: {error}" if error else "Live stopped."
        self.status_var.set(msg)
        if wav and os.path.exists(wav):
            if messagebox.askyesno("Live recording",
                                   f"{msg}\n\nThe session was saved as {os.path.basename(os.path.splitext(wav)[0])}. "
                                   "Open it now as a take? (This runs the usual analysis on it.)", parent=self):
                self._bg_thread(target=self._process_live_recording, args=(video, wav)).start()

    def _process_live_recording(self, video, wav):
        status = lambda m: self.after(0, self.status_var.set, m)
        st = load_settings()
        try:
            has_video = bool(video and os.path.exists(video))
            result = reprocess_take(
                video_path=video if has_video else None, audio_path=wav,
                out_dir=os.path.dirname(wav) or "recordings", out_name=os.path.splitext(os.path.basename(wav))[0],
                transcript=None, window=st["window_seconds"], hop=st["hop_seconds"],
                whisper_model=st["whisper_model"], openface_exe=st["openface_exe"],
                skip_ser=st["skip_ser"], skip_facs=st["skip_facs"] or not has_video,
                skip_audio_features=st["skip_audio_features"], skip_text_emotion=st["skip_text_emotion"],
                nrc_vad_lexicon_path=st["nrc_vad_lexicon_path"],
                skip_face_emotion=st["skip_face_emotion"] or not has_video,
                hsemotion_model=st["hsemotion_model"], face_sample_fps=st["face_sample_fps"], on_status=status)
        except Exception as e:
            status(f"Analysing the live recording failed: {e}")
            return
        self.after(0, self._load_take, result, "Live recording analysed and loaded.")

    def _toggle_face_source(self):
        """Model face mode: switch what is shown and sent between the model's prediction and the face
        tracked from the video. The model's prediction (and your edits to it) are kept either way."""
        self._show_video_face = not self._show_video_face
        self._update_face_source_btn()
        self.status_var.set("Showing the video's face (for comparison)." if self._show_video_face
                            else "Showing the model's face.")
        self._send_to_unity()

    def _update_face_source_btn(self):
        if not hasattr(self, "face_source_btn"):
            return
        ct, _cv = self._face_arrays()
        live = getattr(self, "_live", None)
        can = (self._model_mode() and self.has_video and ct is not None and len(ct) > 0) or \
            (live is not None and live.camera_index is not None)
        if not can:
            self._show_video_face = False
        self.face_source_btn.configure(state="normal" if can else "disabled",
                                       text="Show model face" if self._show_video_face else "Show video face")

    def _after_model_mode_change(self):
        self._clear_history()  # steps from the other mode don't apply here
        self._update_face_source_btn()
        self._update_source_badge()
        self._draw_timeline()
        self._update_circumplex()
        self._refresh_sliders()
        self._update_playhead()
        self._send_to_unity()

    def _on_transcribe_toggle(self):
        st = load_settings()
        st["transcribe"] = bool(self.transcribe_var.get())
        try:
            save_settings(st)
        except OSError as e:
            print(f"[warn] could not save the Transcribe tick: {e}")
        self.status_var.set("Transcribing is on for the next analysis." if st["transcribe"] else
                            "Transcribing is off: the next analysis makes no transcript and no word emotion.")

    def _on_model_face_toggle(self):
        if getattr(self, "_live", None) is not None:  # live: the face always comes from the model, from your voice
            self.model_face_var.set(True)
            self.status_var.set("Live: the face is already predicted from your voice by the model.")
            return
        if self.model_face_var.get() and not self._model_enabled():
            self.model_face_var.set(False)
            self.status_var.set("Model is off. Tick \"Use model\" first.")
            return
        if self.model_face_var.get():
            if self._fresh_valid():
                if not self._predict_face():
                    self.model_face_var.set(False)
            else:
                self.model_face_var.set(False)  # turns itself on once the fresh analysis is done
                self._start_fresh_voice()
                self._after_model_mode_change()
                return
        else:
            self.status_var.set("Using captured face.")
        self._after_model_mode_change()

    def _model_face_values_at(self, t):
        times, names, vals = self.pred_face
        return {n: float(np.interp(t, times, vals[j])) for j, n in enumerate(names)}

    def _face_arrays(self):
        """(times, values[names x frames]) for fast interpolation; rebuilt after any edit/reload."""
        if getattr(self, "_face_cache", None) is None:
            if not self.au_names or not self.facs_curves:
                self._face_cache = (None, None)
            else:
                first = self.facs_curves[self.au_names[0]]
                times = np.array([pt[0] for pt in first])
                vals = np.array([[c[i][1] if i < len(c) else 0.0 for i in range(len(first))]
                                 for c in (self.facs_curves[n] for n in self.au_names)])
                self._face_cache = (times, vals)
        return self._face_cache

    def _face_values_at(self, t):
        """Face values at time t, linearly blended between the two surrounding frames (so motion is
        smooth, not stepped). Where no face was tracked (a gap, or nothing within 0.12 s) -> zeros."""
        if getattr(self, "pred_face", None) is not None and getattr(self, "model_face_var", None) is not None \
                and self.model_face_var.get() and not getattr(self, "_show_video_face", False):
            return self._model_face_values_at(t)
        times, vals = self._face_arrays()
        if times is None or len(times) == 0:
            return None
        i = int(np.searchsorted(times, t))
        if 0 < i < len(times) and times[i] - times[i - 1] <= 0.2:
            span = times[i] - times[i - 1]
            a = (t - times[i - 1]) / span if span > 0 else 0.0
            v = vals[:, i - 1] * (1 - a) + vals[:, i] * a
        else:
            cands = [j for j in (i - 1, i) if 0 <= j < len(times)]
            j = min(cands, key=lambda k: abs(times[k] - t)) if cands else None
            v = vals[:, j] if j is not None and abs(times[j] - t) <= 0.12 else np.zeros(len(self.au_names))
        return dict(zip(self.au_names, v.tolist()))

    # ------------------------------------------------------------ zero the resting face (Unity output only)
    def _rest_current_key(self):
        v = self.args.video
        return (v, os.path.getmtime(v)) if v and os.path.exists(v) else None

    def _ensure_rest(self):
        """True if the resting face for the loaded video is ready. Otherwise starts reading it from the
        video's first frame in the background (and returns False until it is done)."""
        key = self._rest_current_key()
        if key is None:
            self.zero_rest_var.set(False)
            messagebox.showinfo("Zero resting face", "Needs a video (its first frame sets the resting face).", parent=self)
            return False
        if self._rest_base is not None and self._rest_key == key:
            return True
        if self._rest_busy or self._rest_failed == key:
            return False
        self._rest_busy = True
        self.status_var.set("Reading first frame...")
        self._bg_thread(target=self._rest_worker, args=(key,), daemon=True).start()
        return False

    def _rest_worker(self, key):
        try:
            base = first_frame_blendshapes(key[0])
        except Exception as e:
            self.after(0, self._rest_done, key, None, str(e))
            return
        self.after(0, self._rest_done, key, base, None)

    def _rest_done(self, key, base, err):
        self._rest_busy = False
        if err:
            self._rest_failed = key
            self.zero_rest_var.set(False)
            self.status_var.set(f"Zero resting face failed: {err}")
            return
        self._rest_base, self._rest_key, self._rest_failed = base, key, None
        top = max(base, key=base.get)
        self.status_var.set(f"Resting face zeroed (largest: {top} {base[top]:.2f}).")
        self._send_to_unity()

    def _zero_rest(self, values):
        """values minus the resting face, floored at 0. Blinks and eye direction are left alone (a closed
        eye in frame 0 is not a resting expression)."""
        if any(n.startswith("AU") for n in values):
            values = au_to_arkit(values)
        out = dict(values)
        for n, b in (self._rest_base or {}).items():
            if n in out and not n.startswith(("eyeBlink", "eyeLook")):
                out[n] = max(0.0, out[n] - b)
        return out

    def _on_zero_rest_toggle(self):
        self._save_ticks()
        self._update_pipeline_graph()
        if self.zero_rest_var.get():
            if self._ensure_rest():
                self.status_var.set("Resting face zeroed.")
                self._send_to_unity()
        else:
            self.status_var.set("Resting face restored.")
            self._send_to_unity()

    def _output_values(self, tt):
        """The face values that go out at time tt: face values -> zero resting face -> Rhubarb mix ->
        Boost all. Head values (HeadPitch/Yaw/Roll) are included when the take has them."""
        values = self._face_values_at(tt)
        if values is None:
            values = {}
        if values and self.zero_rest_var.get() and self._ensure_rest():
            values = self._zero_rest(values)  # before the Rhubarb mix, so the mouth layer stays as is
        if self._rhubarb_active():
            if any(n.startswith("AU") for n in values):
                values = au_to_arkit(values)
            values = rhubarb.mix(values, self.rhubarb_cues, self._rhubarb_strength_at(tt), tt)
        values = self._apply_boosts(values)
        return values

    def _face_view_open(self):
        fv = getattr(self, "_face_view", None)
        return fv is not None and fv.winfo_exists()

    def _sending(self):
        return bool(getattr(self, "send_unity_var", None) and self.send_unity_var.get() and self._unity_sender)

    def _send_to_unity(self, t=None):
        """Sends the face values at time t (default: the playhead) as one UDP datagram (blendshapes
        as-is; AUs are converted to ARKit names by UnitySender), and shows them in the Face view window
        if it is open. Called on playhead moves and edits, and every ~10 ms by _unity_loop() during playback."""
        if getattr(self, "_live", None) is not None:
            return  # live mode sends and shows its own values (see _live_tick)
        sending, viewing = self._sending(), self._face_view_open()
        if not (sending or viewing):
            return
        tt = self.cur if t is None else t
        try:
            values = self._output_values(tt)
        except Exception as e:
            self.status_var.set(f"Could not work out the face values: {e}")
            return
        if viewing:
            try:
                shown = au_to_arkit(values) if any(n.startswith("AU") for n in values) else dict(values)
                if not self.send_head_var.get():  # the preview shows what is sent
                    for n in HEAD_NAMES:
                        shown.pop(n, None)
                self._face_view.show(shown)
            except Exception as e:
                self.status_var.set(f"Face view: {e}")
        if not sending or not values:
            return
        try:
            packet = self._unity_sender.send(values, send_head=self.send_head_var.get())
            self._unity_sent += 1
            now = time.perf_counter()
            if now - self._unity_label_t > 0.5:
                self._unity_label_t = now
                self.unity_status_var.set(f"{self._unity_sent} sent" if packet else "nothing to send")
        except Exception as e:
            self.send_unity_var.set(False)
            self._unity_sender = None
            self.status_var.set(f"Stopped sending: {e}")

    def _save_face_model_path(self, path):
        """Remembers the head chosen in the face view."""
        st = load_settings()
        st["face_model_path"] = path
        try:
            save_settings(st)
        except OSError as e:
            print(f"[warn] could not save the head path: {e}")

    def _ensure_unity_loop(self):
        """During playback, sends on its own ~100 Hz timer from the playback clock, independent of
        the (slower, uneven) video/UI redraw - that is what keeps the Unity face moving smoothly."""
        if self.playing and (self._sending() or self._face_view_open()) \
                and not getattr(self, "_unity_loop_running", False):
            self._unity_loop_running = True
            self._unity_loop()

    def _unity_loop(self):
        if not (self.playing and (self._sending() or self._face_view_open())):
            self._unity_loop_running = False
            return
        self._send_to_unity(self._play_time())
        self.after(10, self._unity_loop)

    # ------------------------------------------------------- face-value sliders
    # ------------------------------------------------------------ pipeline graph
    def _build_pipeline_graph(self, stage):
        """Right of the face sliders: which parts of the pipeline the app is using right now. Used parts are
        lit, unused ones grey. Static - it follows the mode and the ticked options, nothing animates."""
        panel = tk.Frame(stage, bg=PANEL, width=PIPE_W, height=260, highlightthickness=1, highlightbackground=LINE)
        panel.pack(side="right", fill="y", padx=(10, 0))
        panel.pack_propagate(False)
        tk.Label(panel, text="What is being used", bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(fill="x", padx=10, pady=(8, 0))
        self.pipe_mode_var = tk.StringVar()
        tk.Label(panel, textvariable=self.pipe_mode_var, bg=PANEL, fg=TEXT_DIM, font=("Courier", 8),
                 anchor="w").pack(fill="x", padx=10)
        self.pipe_canvas = tk.Canvas(panel, width=PIPE_W - 8, height=PIPE_H, bg=PANEL, highlightthickness=0)
        self.pipe_canvas.pack(padx=4, pady=(2, 4))
        self._pipe_state = None

    def _update_pipeline_graph(self):
        if not hasattr(self, "pipe_canvas"):
            return
        mf = self._model_mode()
        unity = bool(self.send_unity_var.get()) if hasattr(self, "send_unity_var") else False
        zero_on = bool(self.zero_rest_var.get()) if hasattr(self, "zero_rest_var") else False
        cf = (not mf) and bool(self.facs_curves)
        rh = self._rhubarb_active()
        emo_model = mf or bool(self.model_keyframes)
        vid = bool(self.has_video)
        aud = bool(self.args.audio)
        vf = mf or bool(getattr(self.args, "audio_features_csv", None)) or self._fresh_voice is not None
        a = {
            "video": vid, "audio": aud, "tracker": cf, "face_emo": vid and bool(self.face_keyframes or getattr(self, "facs_keyframes", [])) and not mf,  # Model face: not shaping the output
            "voice_feat": vf, "voice_emo": bool(self.voice_keyframes), "text_emo": bool(self.text_keyframes),
            "rhubarb": rh, "face_model": mf, "emo_model": emo_model,
            "face_edits": mf or cf, "emo_edits": emo_model and bool(self.keyframes),
            # lit whenever an output stage changes the face - it shapes the 3D preview too, Send ticked or not
            "post": (mf or cf) and ((zero_on and vid) or rh or self.boost != 1.0 or self.brow_boost != 1.0),
            "unity": unity and (mf or cf),
        }
        # which learners the loaded model uses, shown in brackets on the model boxes
        km = getattr(self, "_knn_model", None) if self._model_enabled() else None
        kinds = None
        if km is not None:
            em = getattr(km, "emotion_model", None)
            ctx = getattr(km, "context", 0)
            kinds = ((em.label() if em is not None and hasattr(em, "label") else "KNN"),
                     (km.label() if hasattr(km, "label") else "KNN"), ctx)
        state = (tuple(sorted(a.items())), mf, kinds)
        if state == self._pipe_state:
            return
        self._pipe_state = state
        self.pipe_mode_var.set("Model face (audio only)" if mf else ("Captured face (video)" if cf else "No face data"))
        cv = self.pipe_canvas
        cv.delete("all")
        x0, dx, y0, dy = 38, 84, 18, 36

        def size(n):
            if n in PIPE_SMALL:
                return (52, 18)
            return (68, 28) if "\n" in PIPE_NODES[n][0] else (68, 24)

        def pos(n):
            _, col, row, _ = PIPE_NODES[n]
            return x0 + col * dx, y0 + row * dy

        def line(pts, lit, dashed=False):
            cv.create_line(*pts, fill=TEXT if lit else LINE, width=2 if lit else 1, dash=(3, 3) if dashed else None)

        def edge(src, dst, lit, dashed=False, via=None, over=False, back=False):
            (xs, ys), (xd, yd) = pos(src), pos(dst)
            ws, hs = size(src)
            wd, hd = size(dst)
            if via is not None and back:    # right of src, up at x=via, then into the underside of dst
                pts = [xs + ws / 2, ys, via, ys, via, yd + hd / 2 + 8, xd + 22, yd + hd / 2 + 8, xd + 22, yd + hd / 2]
            elif via is not None:           # leave the right of src, run along, rise/fall at x=via
                pts = [xs + ws / 2, ys, via, ys, via, yd, xd - wd / 2, yd]
            elif PIPE_NODES[src][1] == PIPE_NODES[dst][1]:   # same column: bottom to top
                pts = ([xs, ys + hs / 2, xd, yd - hd / 2] if yd > ys else [xs, ys - hs / 2, xd, yd + hd / 2])
            else:
                pts = [xs + ws / 2, ys, xd - wd / 2, yd]
            line(pts, lit, dashed)

        unity_lit = a["unity"]
        # grey base path first, lit lines are drawn over it
        edge("face_edits", "post", False)
        edge("post", "unity", False)
        edge("rhubarb", "post", False, via=252)
        edge("emo_edits", "face_model", mf, dashed=True, via=248, back=True)   # Model face follows the emotion edits
        edge("video", "tracker", cf)
        edge("video", "face_emo", a["face_emo"])
        edge("audio", "voice_feat", vf and aud)
        edge("audio", "voice_emo", a["voice_emo"] and aud)
        edge("audio", "text_emo", a["text_emo"] and aud)
        edge("audio", "rhubarb", rh and aud)
        edge("voice_feat", "emo_model", emo_model and vf)
        edge("voice_emo", "emo_model", emo_model and a["voice_emo"])
        edge("text_emo", "emo_model", emo_model and a["text_emo"])
        edge("voice_feat", "face_model", mf)
        edge("emo_model", "face_model", mf)
        edge("emo_model", "emo_edits", a["emo_edits"])
        edge("face_emo", "emo_edits", a["face_emo"] and a["emo_edits"], dashed=True, via=164)  # starting curve and "match value"
        edge("face_model", "face_edits", mf)
        edge("tracker", "face_edits", cf)
        # face values pass through whichever output stages are on, then out to Unity when Send is ticked
        chain = ["face_edits"] + (["post"] if a["post"] else []) + (["unity"] if unity_lit else [])
        for s_, d_ in zip(chain, chain[1:]):
            edge(s_, d_, True)
        if a["post"] and rh:
            edge("rhubarb", "post", True, via=252)
        short = {"KNN": "KNN", "Gaussian process": "GP", "PCA + kernel ridge": "PCA+KRR"}
        for name, (label, _, _, kind) in PIPE_NODES.items():
            x, y = pos(name)
            w, h = size(name)
            if kinds and name in ("emo_model", "face_model"):
                k = short.get(kinds[0] if name == "emo_model" else kinds[1], "?")
                label = f"{label}\n({k}{', +' + str(kinds[2]) if kinds[2] else ''})"
                h = 28
            on = a[name]
            cv.create_rectangle(x - w / 2, y - h / 2, x + w / 2, y + h / 2,
                                fill=PIPE_KIND_C[kind] if on else PANEL2, outline=PIPE_KIND_C[kind] if on else LINE)
            cv.create_text(x, y, text=label, fill="#ffffff" if on else TEXT_FAINT,
                           font=("Helvetica", 7, "bold" if on else "normal"))

    def _build_slider_panel(self, stage):
        """Right of the emotion/guesses box: one slider per face value (the 52 blendshapes, or AUs)
        for the selected emotion keyframe's frame. Editing changes that single frame only for now
        (spreading an edit over neighbouring frames is a later decision)."""
        panel = tk.Frame(stage, bg=PANEL, height=260, highlightthickness=1, highlightbackground=LINE)
        panel.pack(side="left", fill="both", expand=True, padx=(10, 0))
        panel.pack_propagate(False)
        self.slider_title_var = tk.StringVar(value="Face values - select a keyframe")
        tk.Label(panel, textvariable=self.slider_title_var, bg=PANEL, fg=TEXT, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(fill="x", padx=10, pady=(8, 2))
        body = tk.Frame(panel, bg=PANEL)
        body.pack(fill="both", expand=True, padx=(6, 0), pady=(0, 4))
        # Left: the 3D face, fixed (it stays in view while you edit). Right: the sliders, which scroll.
        self._face_view = FaceViewPane(body, model_path=load_settings().get("face_model_path") or None,
                                       on_model_chosen=self._save_face_model_path, wheel_zoom=False, compact=True,
                                       bg=PANEL, fg=TEXT, dim=TEXT_DIM, panel=PANEL2, width=260, height=220)
        self._face_view.pack_propagate(False)
        self._face_view.pack(side="left", fill="y")

        def fit_face(e):
            # about square, up to 60% of the panel's width, so the sliders keep room
            w = int(max(160, min(e.height + 40, e.width * 0.6)))
            if int(self._face_view.cget("width")) != w:
                self._face_view.configure(width=w)
        body.bind("<Configure>", fit_face)
        sliders = tk.Frame(body, bg=PANEL)
        sliders.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.slider_canvas = tk.Canvas(sliders, bg=PANEL, highlightthickness=0)
        sb = tk.Scrollbar(sliders, orient="vertical", command=self.slider_canvas.yview)
        self.slider_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.slider_canvas.pack(side="left", fill="both", expand=True)
        self.slider_inner = tk.Frame(self.slider_canvas, bg=PANEL)
        sl_win = self.slider_canvas.create_window((0, 0), window=self.slider_inner, anchor="nw")
        self.slider_canvas.bind("<Configure>", lambda e: self.slider_canvas.itemconfigure(sl_win, width=e.width))
        self.slider_inner.bind("<Configure>", lambda e: self.slider_canvas.configure(
            scrollregion=self.slider_canvas.bbox("all")))
        wheel = lambda e: self.slider_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units")
        panel.bind("<Enter>", lambda e: panel.bind_all("<MouseWheel>", wheel))
        panel.bind("<Leave>", lambda e: panel.unbind_all("<MouseWheel>"))
        self.slider_scales = {}
        self._slider_names = []
        self._slider_updating = False
        self._refresh_sliders(rebuild=True)

    def _kf_time(self):
        if self.keyframes and 0 <= self.selected_kf < len(self.keyframes):
            return self.keyframes[self.selected_kf]["t"]
        return None

    @staticmethod
    def _frame_index_gap(pts, t, max_gap=0.12):
        """Like _frame_index but None when the nearest sample is more than max_gap seconds away
        (a stretch where no face was tracked) - so gaps read as 'no data', not as the last value."""
        if not pts:
            return None
        i = EnrollmentPanel._frame_index(pts, t)
        return i if abs(pts[i][0] - t) <= max_gap else None

    @staticmethod
    def _frame_index(pts, t):
        """Index of the sample in a [[t, v], ...] curve (sorted by time) nearest to time t (binary search)."""
        lo, hi = 0, len(pts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if pts[mid][0] < t:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and abs(pts[lo - 1][0] - t) <= abs(pts[lo][0] - t):
            return lo - 1
        return lo

    def _refresh_sliders(self, rebuild=False):
        if not hasattr(self, "slider_inner"):
            return
        if hasattr(self, "rhubarb_scale"):
            self._slider_updating = True
            try:
                if RHUBARB_PER_KEYFRAME:
                    k = self.keyframes[self.selected_kf] if self.keyframes and 0 <= self.selected_kf < len(self.keyframes) else None
                    self.rhubarb_scale.set(int(round((k.get("rhubarb", rhubarb.DEFAULT_STRENGTH) if k else rhubarb.DEFAULT_STRENGTH) * 100)))
                else:
                    self.rhubarb_scale.set(int(round(self.rhubarb_strength * 100)))
                on = bool(getattr(self, "rhubarb_on_var", None) and self.rhubarb_on_var.get())
                self.rhubarb_note_var.set("(off)" if not on else ("" if getattr(self, "rhubarb_cues", None) else "(not run yet)"))
            finally:
                self._slider_updating = False
        names_now = list(self.pred_face[1]) if self._model_mode() else list(self.au_names)
        if rebuild or self._slider_names != names_now:
            for w in self.slider_inner.winfo_children():
                w.destroy()
            self.slider_scales = {}
            self.slider_labels = {}
            self._slider_names = names_now
            self.slider_inner.grid_columnconfigure(0, weight=1)
            for i, name in enumerate(self._slider_names):
                r, c = 2 * i, 0  # name on one line, its slider on the line below (full width)
                lbl = tk.Label(self.slider_inner, text=name, bg=PANEL, fg=TEXT_DIM, font=("Courier", 8),
                               anchor="w", cursor="hand2")
                lbl.grid(row=r, column=c, sticky="w", pady=(3, 0))
                self.slider_labels[name] = lbl
                lbl.bind("<Button-1>", lambda e, n=name: self.set_active_au(n))  # click a name: show its curve
                sc = tk.Scale(self.slider_inner, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
                              length=90, width=9, sliderlength=12, bg=PANEL, fg=TEXT, troughcolor=PANEL2,
                              highlightthickness=0, bd=0, font=("Courier", 7),
                              command=lambda v, n=name: self._on_slider(n, v))
                sc.grid(row=r + 1, column=c, sticky="ew", padx=(0, 6))
                self.slider_scales[name] = sc
        model_mode = self._model_mode()
        for sc in self.slider_scales.values():
            sc.configure(state="normal")
        orig = self._pred_orig if model_mode else None
        for j, (name, lbl) in enumerate(getattr(self, "slider_labels", {}).items()):
            edited = bool(orig is not None and orig.shape == self.pred_face[2].shape and name in self.pred_face[1]
                          and np.any(np.abs(self.pred_face[2][self.pred_face[1].index(name)]
                                            - orig[self.pred_face[1].index(name)]) > 1e-9))
            lbl.configure(fg=EDITED_C if edited else TEXT_DIM)  # orange = you edited this blendshape
        if model_mode:
            t = self._kf_time()
            if t is None:
                self.slider_title_var.set("Model face - select a keyframe")
                return
            w = self._pred_window_at(t)
            self.slider_title_var.set(f"Model face @ {self.pred_face[0][w]:.2f}s")
            self._slider_updating = True
            try:
                for j, name in enumerate(self.pred_face[1]):
                    if name in self.slider_scales:
                        self.slider_scales[name].set(float(self.pred_face[2][j, w]))
            finally:
                self._slider_updating = False
            return
        t = self._kf_time()
        if not self.slider_scales or t is None:
            self.slider_title_var.set("Face values - no face data" if not self.slider_scales
                                       else "Face values - select a keyframe")
            return
        self.slider_title_var.set(f"Face values @ {t:.2f}s")
        self._slider_updating = True
        try:
            for name, sc in self.slider_scales.items():
                pts = self.facs_curves.get(name)
                i = self._frame_index_gap(pts, t)
                sc.set(pts[i][1] if i is not None else 0.0)
        finally:
            self._slider_updating = False

    def _pred_window_at(self, t):
        """Index of the model-prediction window nearest to time t."""
        return int(np.argmin(np.abs(self.pred_face[0] - t)))

    def _set_pred_value(self, j, w, value):
        """Sets one value of the model's predicted face (also used by undo/redo)."""
        if getattr(self, "pred_face", None) is None or j >= self.pred_face[2].shape[0] or w >= self.pred_face[2].shape[1]:
            return
        self.pred_face[2][j, w] = value
        self._jump_to(float(self.pred_face[0][w]))
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()
        self._refresh_sliders()
        self._send_to_unity()

    def _edit_pred(self, j, w, value):
        old = float(self.pred_face[2][j, w])
        new = max(0.0, min(1.0, float(value)))
        self.pred_face[2][j, w] = new
        self._record(("pred", j, w), old, new, lambda val, jj=j, ww=w: self._set_pred_value(jj, ww, val))
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()
        self._send_to_unity()

    def _on_slider(self, name, value):
        if self._slider_updating:
            return
        if self._model_mode():  # editing the model's predicted face at the selected keyframe's window
            t = self._kf_time()
            if t is not None and name in self.pred_face[1]:
                j, w = self.pred_face[1].index(name), self._pred_window_at(t)
                # Tk fires the slider's command later (when idle) even for a programmatic set(), rounded to
                # 0.01 - that is not an edit. Only a move of at least one slider step counts.
                if abs(float(value) - float(self.pred_face[2][j, w])) < 0.0051:
                    return
                self._edit_pred(j, w, value)
            return
        t = self._kf_time()
        pts = self.facs_curves.get(name)
        if self._model_mode() or t is None or not pts:
            return
        i = self._frame_index_gap(pts, t)
        if i is None:  # no tracked frame here - don't edit a far-away frame by mistake
            return
        old = pts[i][1]
        if abs(float(value) - old) < 0.0051:  # the slider's own 0.01 rounding after a refresh, not an edit
            return
        pts[i][1] = max(0.0, min(1.0, float(value)))
        self._record(("facs", name, i), old, pts[i][1], lambda val, n=name, j=i: self._set_face_value(n, j, val))
        self._face_cache = None
        self._send_to_unity()
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()

    def set_active_au(self, au):
        self.active_au = au
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()
        self._update_playhead()

    # ------------------------------------------------------------- video
    def _on_video_resize(self, _e=None):
        """The video box changed size (window maximised or resized): draw the current frame again to fit."""
        self._last_frame_idx = -1
        try:
            self._render_video_at(self.cur)
        except Exception:
            pass

    def _render_video_at(self, t):
        """Shows the video frame at time t. During playback the main reader steps forward through the
        frames in between (cheap) instead of seeking: a seek has to decode from the previous keyframe,
        which takes tens of milliseconds and made playback stutter and fall behind. A jump while not
        playing (scrubbing, a click) goes to a background reader instead, so the panel never waits for it:
        the picture follows as soon as the frame is decoded, always the latest one asked for."""
        cw = max(self.video_canvas.winfo_width(), 100)
        ch = max(self.video_canvas.winfo_height(), 100)
        if not self.has_video:
            self.video_canvas.delete("frame")
            self.video_canvas.create_text(cw / 2, ch / 2, text="no video loaded", fill=TEXT_FAINT,
                                           font=("Courier", 10), tags=("frame",))
            return
        frame_idx = min(self.frame_count - 1, max(0, int(t * self.fps)))
        if frame_idx == getattr(self, "_last_frame_idx", -1):
            return
        nxt = getattr(self, "_cap_next", None)
        if not self.playing and not (nxt is not None and 0 <= frame_idx - nxt <= 2):
            self._request_frame(frame_idx)   # scrubbing / jumping: decode in the background
            return
        if nxt is None or not (0 <= frame_idx - nxt <= 30):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        else:
            for _ in range(frame_idx - nxt):  # skip the frames in between without converting them
                self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            self._last_frame_idx, self._cap_next = -1, None
            return
        self._cap_next = frame_idx + 1
        self._show_frame(frame_idx, frame)

    def _show_frame(self, frame_idx, frame):
        cw = max(self.video_canvas.winfo_width(), 100)
        ch = max(self.video_canvas.winfo_height(), 100)
        self._last_frame_idx = frame_idx
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        scale = min((cw - 4) / w, (ch - 4) / h)  # fit the box, whatever its size
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
        img = Image.fromarray(frame)
        self.video_photo = ImageTk.PhotoImage(img)  # keep reference
        self.video_canvas.delete("frame")
        self.video_canvas.create_image(cw / 2, ch / 2, image=self.video_photo, tags=("frame",))
        self.video_canvas.create_text(50, ch - 10, text=f"frame {frame_idx}", fill=TEXT_FAINT,
                                       font=("Courier", 8), tags=("frame",))

    def _request_frame(self, frame_idx):
        """Asks the background reader for a frame; only the latest request counts (older ones are dropped)."""
        import threading
        path = getattr(self, "_video_path", None)
        if not path:
            return
        if getattr(self, "_seek_thread", None) is None:
            self._seek_cond = threading.Condition()
            self._seek_req = None
            self._seek_thread = threading.Thread(target=self._seek_loop, daemon=True)
            self._seek_thread.start()
        with self._seek_cond:
            self._seek_req = (path, frame_idx)
            self._seek_cond.notify()
        if not getattr(self, "_seek_polling", False):
            self._seek_polling = True
            self.after(15, self._poll_bg_frame)

    def _poll_bg_frame(self):
        """Main thread: picks up the frame the background reader finished (Tk is only touched here)."""
        with self._seek_cond:
            done, self._seek_done = getattr(self, "_seek_done", None), None
            busy = self._seek_req is not None or getattr(self, "_seek_busy", False)
        if done is not None:
            self._show_bg_frame(*done)
        if busy or done is not None:
            self.after(15, self._poll_bg_frame)
        else:
            self._seek_polling = False

    def _seek_loop(self):
        cap, cap_path = None, None
        while True:
            with self._seek_cond:
                while self._seek_req is None:
                    self._seek_cond.wait()
                path, idx = self._seek_req
                self._seek_req = None
                self._seek_busy = True
            try:
                if path != cap_path:
                    if cap is not None:
                        cap.release()
                    cap, cap_path = cv2.VideoCapture(path), path
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
            except Exception:
                ok = False
            with self._seek_cond:
                self._seek_busy = False
                if ok:
                    self._seek_done = (path, idx, frame)  # the newest finished frame; the main thread shows it

    def _show_bg_frame(self, path, idx, frame):
        # still the same video, and not overtaken by playback in the meantime
        if path == getattr(self, "_video_path", None) and not self.playing:
            self._show_frame(idx, frame)

    def _on_timeline_resize(self, e):
        """The timeline got taller or shorter (window maximised/resized): make the lanes fill it."""
        global TRACK_H, TIMELINE_H, EMO_H, AUDIO_H
        rows = len(ROW_NAMES)
        shares = 0.6 + 1 + (rows - 2)  # Audio 0.6, Emotion 1 (+ its thin guess lanes), the others 1 each
        new_h = int(max(36, min(140, (e.height - 26 - 14 - 10 * (rows - 1) - N_EMO_LANES * EMO_LANE_PX) / shares)))
        if new_h == TRACK_H:
            return
        TRACK_H, EMO_H, AUDIO_H = new_h, new_h + N_EMO_LANES * EMO_LANE_PX, max(24, int(0.6 * new_h))
        TIMELINE_H = 26 + AUDIO_H + EMO_H + TRACK_H * (rows - 2) + 10 * (rows - 1) + 14
        try:
            self._draw_gutter()
            self._draw_timeline()
            self._update_playhead()
        except Exception:
            pass  # nothing loaded yet; the next normal redraw uses the new size

    # ---------------------------------------------------------------- ruler
    @staticmethod
    def _row_h(row):
        return AUDIO_H if row == 0 else EMO_H if row == 1 else TRACK_H

    def _y(self, row):
        return 26 + sum(self._row_h(r) for r in range(row)) + 10 * row

    def _emo_layout(self):
        """Emotion row: (y of the final-emotion line, {guess: y of its lane}, band height of the final
        emotion, lane height). The final emotion's diamonds sit in the top band, one thin lane per guess below."""
        y0 = self._y(1)
        lane = EMO_LANE_PX
        band = EMO_H - lane * len(EMO_LANES)
        ys = {name: y0 + band + lane * (i + 0.5) for i, (name, *_r) in enumerate(EMO_LANES)}
        return y0 + band / 2, ys, band, lane

    def _lane_w(self):
        """Current on-screen width (px) of the full clip duration - LANE_W at
        zoom=1.0 (the original fixed layout), scaled up as the practitioner
        zooms in so long takes stop being cramped into a fixed width."""
        return LANE_W * self.zoom

    def _draw_gutter(self):
        """Row labels (Audio/Emotion/FACS) live in their own small fixed
        canvas next to the scrollable timeline, so they stay visible instead
        of scrolling out of view when zoomed in on a later part of the clip.
        Doesn't depend on zoom/duration, so it's only drawn once."""
        self.timeline_gutter.delete("all")
        self.timeline_gutter.create_text(2, 13, text="Timeline", fill=TEXT, font=("Helvetica", 9, "bold"), anchor="w")
        for i, name in enumerate(ROW_NAMES):
            y = self._emo_layout()[0] if i == 1 else self._y(i) + self._row_h(i) / 2
            self.timeline_gutter.create_text(10, y, text=name, fill=TEXT_DIM,
                                              font=("Helvetica", 9), anchor="w")
        _, ys, _, _ = self._emo_layout()
        for name, _attr, color, _tag in EMO_LANES:
            self.timeline_gutter.create_text(20, ys[name], text=name, fill=color,
                                              font=("Helvetica", 7), anchor="w")

    def _draw_ruler(self):
        lane_w = self._lane_w()
        pxps = lane_w / self.duration if self.duration else 1.0
        step = _nice_time_step(80 / pxps) if pxps > 0 else 1.0
        y = 14
        t = 0.0
        while t <= self.duration + 1e-6:
            x = (t / self.duration) * lane_w if self.duration else 0
            label = f"{t:.1f}s" if step < 1 else f"{int(round(t))}s"
            self.timeline.create_text(x, y, text=label, fill=TEXT_FAINT,
                                       font=("Courier", 8), anchor="n")
            t += step
        self.timeline.create_line(0, y + 12, lane_w, y + 12, fill=LINE)

    def _draw_lane_backgrounds(self):
        lane_w = self._lane_w()
        for i in range(len(ROW_NAMES)):
            self.timeline.create_rectangle(0, self._y(i), lane_w, self._y(i) + self._row_h(i),
                                            fill=PANEL2, outline="", tags=("lane_bg",))
        # thin guess lanes inside the Emotion row, every other one a shade lighter
        _, ys, _, lane = self._emo_layout()
        for i, (name, *_r) in enumerate(EMO_LANES):
            if i % 2 == 0:
                self.timeline.create_rectangle(0, ys[name] - lane / 2, lane_w, ys[name] + lane / 2,
                                                fill="#f1f1f4", outline="", tags=("lane_bg",))

    # ----------------------------------------------------------- selection (right-drag)
    def _t_at_event(self, event):
        lane_w = self._lane_w()
        if lane_w <= 0 or not self.duration:
            return None
        return max(0.0, min(1.0, self.timeline.canvasx(event.x) / lane_w)) * self.duration

    def _sel_start(self, event):
        self._sel_anchor = self._t_at_event(event)
        self._sel_moved = False

    def _sel_drag(self, event):
        t = self._t_at_event(event)
        if t is None or self._sel_anchor is None:
            return
        pxps = self._lane_w() / self.duration
        if abs(t - self._sel_anchor) * pxps > 3:
            self._sel_moved = True
        if self._sel_moved:
            self.sel = (min(t, self._sel_anchor), max(t, self._sel_anchor))
            self._draw_selection_band()
            self._update_circumplex()

    def _sel_end(self, event):
        if not self._sel_moved:  # a plain right click clears the selection
            self.sel = None
        elif not self._sel_indices():
            self.status_var.set("No points in that range.")
            self.sel = None
        self._draw_selection_band()
        self._update_circumplex()

    def _draw_selection_band(self):
        self.timeline.delete("sel_band")
        if not self.sel or not self.duration:
            return
        lane_w = self._lane_w()
        x0, x1 = (t / self.duration * lane_w for t in self.sel)
        self.timeline.create_rectangle(x0, self._y(1), x1, self._y(1) + EMO_H, fill="#ffd9b3", outline=EMOTION_C,
                                       tags=("sel_band",))
        self.timeline.tag_raise("sel_band", "lane_bg")  # above the lane backgrounds, below the points

    # ---------------------------------------------------------------- audio
    def _draw_waveform(self):
        y0 = self._y(0)
        n = len(self.wave_bins)
        lane_w = self._lane_w()
        for i, val in enumerate(self.wave_bins):
            x = 4 + i * (lane_w - 8) / n
            h = 4 + val * (AUDIO_H - 8)
            self.timeline.create_line(x, y0 + AUDIO_H / 2 - h / 2, x, y0 + AUDIO_H / 2 + h / 2,
                                       fill=AUDIO_C, width=1)

    # ------------------------------------------------------------- emotion
    def _draw_emotion_track(self):
        """
        The Emotion row: the final (editable) emotion as diamonds on the top line, then one thin
        read-only lane per guess (voice, text, model, face), all at their real timestamps so you can
        see where they sit relative to each other. Only the diamonds are editable.
        """
        mid, ys, band, lane = self._emo_layout()
        lane_w = self._lane_w()
        # "emotion_track" tags every item this method draws, so a partial redraw (after a drag/edit
        # or a playhead-driven selection change) can clear exactly this lane with one delete() call.
        self.timeline.create_line(0, mid, lane_w, mid, fill=LINE, tags=("emotion_track",))

        # One thin lane per guess (voice, text, model, face), below the final emotion.
        hover = {"voice": lambda k: self._on_guess_hover("voice"), "text": lambda k: self._on_guess_hover("text", k),
                 "model": lambda k: self._on_guess_hover("model"), "face": lambda k: self._on_guess_hover("face"),
                 "facs": lambda k: self._on_guess_hover("facs")}
        for name, attr, color, tag in EMO_LANES:
            self._draw_reference_track(getattr(self, attr), color, tag, ys[name], offset=0,
                                        on_enter=hover[name], on_leave=self._on_guess_hover_end,
                                        draw_span=(name == "text"))

        for idx, k in enumerate(self.keyframes):
            x = (k["t"] / self.duration) * lane_w if self.duration else 0
            color = quad_color(k["v"], k["a"])
            low_conf = k.get("confidence", 1.0) < 0.5
            self.timeline.create_polygon(
                x, mid - 7, x + 7, mid, x, mid + 7, x - 7, mid,
                fill=color, outline=("#ffffffaa" if low_conf else "#000040"),
                width=(2 if low_conf else 1), tags=("kf", "emotion_track")
            )
            # No per-diamond click binding anymore - clicking anywhere in the lane (background or a
            # diamond) goes through on_timeline_click -> _sync_selected_keyframe(), which picks the
            # nearest keyframe to wherever was clicked. A dedicated binding here used to compete with
            # that canvas-wide handler (both fired on a diamond click) without keeping selected_kf in
            # sync the rest of the time, which is what caused the editable dot to "stick".
        self._place_selection_ring()

    def _place_selection_ring(self):
        """The ring round the selected emotion point (the one the playhead is at)."""
        self.timeline.delete("sel_ring")
        if not (self.keyframes and 0 <= self.selected_kf < len(self.keyframes) and self.duration):
            return
        mid = self._emo_layout()[0]
        x = (self.keyframes[self.selected_kf]["t"] / self.duration) * self._lane_w()
        self.timeline.create_oval(x - 11, mid - 11, x + 11, mid + 11, outline=EMOTION_C, width=1,
                                  tags=("kf", "emotion_track", "sel_ring"))

    def _draw_reference_track(self, keyframes, color, tag, mid, offset, on_enter=None, on_leave=None,
                               draw_span=False):
        """
        Read-only markers for a reference (voice/text/face) emotion guess, offset above/below
        the lane's center line so they don't sit exactly under the editable diamonds. on_enter/
        on_leave (optional): hover callbacks for the dim-the-others effect - see _on_guess_hover().

        Voice/face are sampled on the window/hop grid, where samples heavily overlap (small hop)
        and there's no real "this guess is active until X" boundary, so they're always just a dot
        at each sample's midpoint "t" (draw_span=False). Text's rows (from
        text_emotion.analyze_words()) are different: start_s/end_s IS a real "active until"
        boundary (see _active_span_kf), so draw_span=True draws those as a thin bar across that
        span - showing at a glance how long each word's guess persists - with the dot kept at the
        front edge (the word's own start) as the hover target.
        """
        if not keyframes:
            return
        lane_w = self._lane_w()
        y = mid + offset
        has_span = draw_span and "start_s" in keyframes[0] and "end_s" in keyframes[0]
        for k in keyframes:
            x = (k["t"] / self.duration) * lane_w if self.duration else 0
            if has_span:
                x0 = (k["start_s"] / self.duration) * lane_w if self.duration else 0
                x1 = (k["end_s"] / self.duration) * lane_w if self.duration else 0
                # Drawn as a thin 2px-tall sliver (visually - it's a span marker, not a button),
                # but hoverable across a taller invisible band so the whole bar responds, not just
                # a pixel-perfect line - a 2px-tall hit target was practically impossible to land on
                # and made the span look unresponsive/"buggy" even though the dot at its front worked.
                # fill=PANEL2 (not "") to match the lane's own background - an empty fill would hit
                # the same "only the outline registers hover" gap fixed earlier for the circumplex
                # dots, making this invisible band untouchable rather than just invisible. Tagged
                # separately from `tag` (not "txt_pt" etc.) so _dim_guesses's itemconfig(tag, fill=...)
                # never recolors it - it must stay background-colored, never the dim/guess color.
                hit = self.timeline.create_rectangle(x0, y - 5, x1, y + 5, fill=PANEL2, outline="",
                                                      tags=(f"{tag}_hit", "emotion_track"))
                self.timeline.create_rectangle(x0, y - 1, x1, y + 1, fill=color, outline="",
                                                tags=(tag, "emotion_track"))
                if on_enter:
                    self.timeline.tag_bind(hit, "<Enter>", lambda e, kk=k: on_enter(kk))
                if on_leave:
                    self.timeline.tag_bind(hit, "<Leave>", lambda e: on_leave())
                x = x0  # hover dot sits at the word's own start, not the span's midpoint
            item = self.timeline.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="",
                                              tags=(tag, "emotion_track"))
            if on_enter:
                self.timeline.tag_bind(item, "<Enter>", lambda e, kk=k: on_enter(kk))
            if on_leave:
                self.timeline.tag_bind(item, "<Leave>", lambda e: on_leave())

    # --------------------------------------------------------------- facs
    def _facs_dots(self):
        """[(time, edited)] for the FACS row. Model face: one per predicted window, edited if ANY blendshape
        there differs from what the model predicted. Captured face: one per emotion keyframe, edited if any
        blendshape's value at that moment differs from what was loaded."""
        if self._model_mode():
            times, _, vals = self.pred_face
            orig = self._pred_orig
            if orig is None or orig.shape != vals.shape:
                return [(float(t), False) for t in times]
            edited = np.any(np.abs(vals - orig) > 1e-9, axis=0)
            return [(float(t), bool(e)) for t, e in zip(times, edited)]
        orig = getattr(self, "_facs_orig", None)
        if orig:  # only the curves that were changed somewhere need checking dot by dot
            changed = {}
            for name, pts in self.facs_curves.items():
                o = orig.get(name)
                if o and len(o) == len(pts) and any(a[1] != b[1] for a, b in zip(pts, o)):
                    changed[name] = pts
            if not changed:
                return [(float(k["t"]), False) for k in self.keyframes]
        out = []
        for k in self.keyframes:
            t, edited = k["t"], False
            if orig:
                for name, pts in changed.items():
                    i = self._frame_index_gap(pts, t)
                    o = orig.get(name)
                    if i is not None and o and i < len(o) and abs(pts[i][1] - o[i][1]) > 1e-9:
                        edited = True
                        break
            out.append((float(t), edited))
        return out

    def _draw_facs_track(self):
        """FACS row: dots only, no curve. A dot turns orange once a FACS value at that time has been
        changed with the sliders."""
        if not SHOW_FACS_TRACK or not self.duration:
            return
        dots = self._facs_dots()
        if not dots:
            return
        y = self._y(2) + TRACK_H / 2
        lane_w = self._lane_w()
        base = MODEL_EMO_C if self._model_mode() else FACS_C
        for t, edited in dots:
            x = (t / self.duration) * lane_w
            r = 5 if edited else 3
            self.timeline.create_oval(x - r, y - r, x + r, y + r, fill=EDITED_C if edited else base,
                                      outline="", tags=("facs_line",))
        self.timeline.create_text(4, self._y(2) + 1, anchor="nw", fill=TEXT_DIM, font=("Courier", 7),
                                  tags=("facs_line",), text="")

    def drag_facs(self, event, idx):
        if self._model_mode():  # drag a predicted window's dot to edit the model's face
            names = self.pred_face[1]
            name = self.active_au if self.active_au in names else names[0]
            y = max(2, min(TRACK_H - 2, event.y - self._y(2)))
            self._edit_pred(names.index(name), idx, 1.0 - (y - 2) / (TRACK_H - 4))
            self._update_playhead()
            self._refresh_sliders()
            return
        if not self.active_au or not self.facs_curves.get(self.active_au):
            return
        y0 = self._y(2)
        y = max(2, min(TRACK_H - 2, event.y - y0))
        v = 1.0 - (y - 2) / (TRACK_H - 4)
        name = self.active_au
        old = self.facs_curves[name][idx][1]
        self.facs_curves[name][idx][1] = max(0.0, min(1.0, v))
        self._record(("facs", name, idx), old, self.facs_curves[name][idx][1],
                     lambda val, n=name, j=idx: self._set_face_value(n, j, val))
        self._face_cache = None
        self._send_to_unity()
        self.timeline.delete("facs_line", "facs_pt")
        self._draw_facs_track()
        self._update_playhead()
        self._refresh_sliders()

    # ------------------------------------------------------------ difference row
    def _diff_series(self):
        """Series for the Difference row, each (times, values):
        'facs'      mean difference of the model's face values from the video's tracked face per window
                    (Model face + a video);
        'emo_voice' distance of the final emotion from the voice guess (speech emotion) at each emotion point;
        'emo_face'  distance of the final emotion from the face guess read from the video (HSEmotion), when a
                    video is loaded;
        'emo_model' distance of the final emotion from the model's emotion guess, when a model is in use."""
        out = {}
        try:
            data, _why = self._output_diff()
        except Exception:
            data = None
        if data is not None:
            out["facs"] = (np.asarray(data["t"], float), np.asarray(data["face_by_time"], float))
        if self.keyframes:
            kf = sorted(self.keyframes, key=lambda k: k["t"])
            t = np.array([k["t"] for k in kf], float)
            fv, fa = np.array([k["v"] for k in kf], float), np.array([k["a"] for k in kf], float)
            for key, guess, ok in (("emo_voice", self.voice_keyframes, True),
                                   ("emo_face", self.face_keyframes, self.has_video),
                                   ("emo_model", self.model_keyframes, True)):
                if not (ok and guess):
                    continue
                g = sorted(guess, key=lambda k: k["t"])
                gt = np.array([k["t"] for k in g], float)
                dv = fv - np.interp(t, gt, [k["v"] for k in g])
                da = fa - np.interp(t, gt, [k["a"] for k in g])
                out[key] = (t, np.hypot(dv, da))
        # How unfamiliar each moment is to each model (Gaussian process models only; KNN has no such measure)
        mk = [k for k in (self.model_keyframes or []) if "unfamiliar" in k]
        if len(mk) >= 2:
            mk = sorted(mk, key=lambda k: k["t"])
            out["unf_emo"] = (np.array([k["t"] for k in mk], float), np.array([k["unfamiliar"] for k in mk], float))
        unf = getattr(self, "_pred_unf", None)
        if self._model_mode() and unf is not None and self.pred_face is not None and len(unf) == len(self.pred_face[0]):
            out["unf_face"] = (np.asarray(self.pred_face[0], float), np.asarray(unf, float))
        return out

    def _draw_diff_track(self):
        """Difference row: the face values (model vs video), and the final emotion against the voice guess and
        against the video's face guess, each in its guess's colour. Higher = further apart. Fixed scales, so takes
        can be compared."""
        if not hasattr(self, "timeline"):
            return
        self.timeline.delete("diff_track")
        if not self.duration:
            return
        lane_w = self._lane_w()
        series = self._diff_series()
        self._diff_sig = tuple((k, round(float(v[1].sum()), 4)) for k, v in sorted(series.items()))
        rows = (
            (DIFF_ROW, (
                ("facs", DIFF_FACS_C, DIFF_FACS_TOP, f"face values, model vs video (max {DIFF_FACS_TOP:g})"),
                ("emo_voice", VOICE_EMO_C, DIFF_EMO_TOP, f"emotion, final vs voice (max {DIFF_EMO_TOP:g})"),
                ("emo_face", FACE_EMO_C, DIFF_EMO_TOP, f"emotion, final vs video face (max {DIFF_EMO_TOP:g})"),
                ("emo_model", MODEL_EMO_C, DIFF_EMO_TOP, f"emotion, final vs model (max {DIFF_EMO_TOP:g})")),
             "needs emotion data (and a video, or Model face + a video, for the other lines)"),
            (UNF_ROW, (
                ("unf_emo", DIFF_UNF_EMO_C, DIFF_UNF_TOP, f"emotion model (max {DIFF_UNF_TOP:g})"),
                ("unf_face", DIFF_UNF_FACE_C, DIFF_UNF_TOP, f"face model, in Model face (max {DIFF_UNF_TOP:g})")),
             "only for Gaussian process models: how unlike the training examples each moment is"),
        )
        for row, specs, empty_msg in rows:
            y0, h = self._y(row), self._row_h(row)
            legend = []
            for key, color, top, label in specs:
                if key not in series:
                    continue
                t, v = series[key]
                if len(t) < 2:
                    continue
                xs = t / self.duration * lane_w
                ys = y0 + h - 3 - np.clip(v / top, 0, 1) * (h - 8)
                pts = np.column_stack([xs, ys]).ravel().tolist()
                line = self.timeline.create_line(*pts, fill=color, width=1.5, tags=("diff_track", f"diff_{key}"),
                                                 dash=(5, 3) if key == "facs" else ())  # the one face line: dashed
                self.timeline.tag_bind(line, "<Enter>", lambda e, k=key: self._on_diff_hover(k))
                self.timeline.tag_bind(line, "<Leave>", lambda e: self._on_guess_hover_end())
                legend.append((label, color, key))
            if not legend:
                legend = [(empty_msg, TEXT_FAINT, None)]
            x = 4
            for label, color, key in legend:
                tags = ("diff_track", f"diff_{key}") if key else ("diff_track",)
                item = self.timeline.create_text(x, y0 + 1, anchor="nw", text=label, fill=color,
                                                 font=("Courier", 7), tags=tags)
                if key:  # hovering a legend label picks out its line, like hovering the line itself
                    self.timeline.tag_bind(item, "<Enter>", lambda e, k=key: self._on_diff_hover(k))
                    self.timeline.tag_bind(item, "<Leave>", lambda e: self._on_guess_hover_end())
                x = self.timeline.bbox(item)[2] + 14
        if getattr(self, "playhead_line", None) is not None:
            self.timeline.tag_raise(self.playhead_line)  # keep the playhead on top of a redrawn row

    # ------------------------------------------------------------ timeline
    def _draw_timeline(self):
        self.timeline.delete("all")
        self._draw_ruler()
        self._draw_lane_backgrounds()
        self._draw_selection_band()
        self._draw_waveform()
        self._draw_emotion_track()
        self._draw_facs_track()
        self._draw_diff_track()
        self.playhead_line = self.timeline.create_line(0, 24, 0, self._y(UNF_ROW) + self._row_h(UNF_ROW),
                                                          fill=PLAYHEAD_C, width=2)
        self.timeline.configure(scrollregion=(0, 0, self._lane_w() + 20, TIMELINE_H))

    def on_timeline_click(self, event):
        """Clicking the timeline selects the nearest emotion keyframe (the diamonds) and jumps the
        playhead to it - the in-between frames aren't selectable. The face-value sliders follow."""
        if not self.keyframes:
            return
        x = self.timeline.canvasx(event.x)
        lane_w = self._lane_w()
        if lane_w <= 0 or not self.duration:
            return
        t = max(0.0, min(1.0, x / lane_w)) * self.duration
        idx = min(range(len(self.keyframes)), key=lambda i: abs(self.keyframes[i]["t"] - t))
        self.selected_kf = idx
        self.cur = self.keyframes[idx]["t"]
        self.timeline.delete("emotion_track")
        self._draw_emotion_track()
        self._render_video_at(self.cur)
        self._update_playhead()
        self._refresh_sliders()
        if self.playing:  # keep audio/video in step after a jump
            self._start_audio_at(self.cur)
            self._play_t0, self._play_cur0 = time.perf_counter(), self.cur

    def on_timeline_drag(self, event):
        """Dragging along the timeline scrubs the playhead continuously (video, readouts and the
        Unity feed all follow in real time). Dragging a curve point is left to that point's handler."""
        if "facs_pt" in self.timeline.gettags("current"):
            return
        if self.playing:
            self.toggle_play()
        lane_w = self._lane_w()
        if lane_w <= 0 or not self.duration:
            return
        x = self.timeline.canvasx(event.x)
        self.cur = max(0.0, min(1.0, x / lane_w)) * self.duration
        now = time.perf_counter()
        if now - getattr(self, "_last_drag_render", 0.0) > 0.03:
            self._last_drag_render = now
            self._render_video_at(self.cur)
        self._update_playhead()

    # -------------------------------------------------------------- zoom
    def zoom_in(self):
        self._set_zoom(self.zoom * ZOOM_STEP)

    def zoom_out(self):
        self._set_zoom(self.zoom / ZOOM_STEP)

    def _auto_fit(self):
        """Fit the timeline to the window once a take has loaded (after the window has its real size)."""
        self.after(80, self.zoom_fit)

    def _fit_zoom(self):
        """The zoom at which the whole clip just fills the timeline's visible width."""
        avail = self.timeline.winfo_width() - 24
        return avail / LANE_W if avail > 50 else 1.0

    def _zoom_limits(self):
        """Zooming out stops at the whole clip in view (Fit); zooming in stops at MAX_PX_PER_S, so a long take
        can still be zoomed in close enough to see each keyframe, and a short one isn't blown up pointlessly."""
        lo = self._fit_zoom()
        hi = MAX_PX_PER_S * (self.duration or 1.0) / LANE_W
        return max(MIN_ZOOM, lo), min(MAX_ZOOM, max(hi, lo))

    def zoom_fit(self):
        """Scale the whole clip to the width the timeline has on screen right now."""
        self.update_idletasks()
        self._set_zoom(self._fit_zoom())
        self.timeline.xview_moveto(0)

    def _set_zoom(self, value):
        lo, hi = self._zoom_limits()
        self.zoom = max(lo, min(hi, value))
        self.zoom_var.set(f"{self.zoom:.1f}x")
        self._draw_timeline()
        self._update_playhead()

    def _on_timeline_wheel(self, event):
        """Ctrl+scroll zooms (centered roughly on the current view); plain
        scroll pans horizontally - only matters once zoomed past the visible
        width, otherwise there's nothing to pan."""
        if event.state & 0x0004:  # Control held
            if event.delta > 0:
                self.zoom_in()
            else:
                self.zoom_out()
        else:
            self.timeline.xview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    # ------------------------------------------------------------ playhead
    # ------------------------------------------------------------ output difference
    def _output_diff(self):
        """Model face (predicted from audio) against the loaded video. Returns (data, reason): data is
        None when it can't be worked out, with reason saying why. Face values are compared before the
        output stages (zero resting face, Rhubarb, Boost all). Emotion: the model's emotion guess against
        the final emotion curve and against the face guess read from the video."""
        if not self._model_mode():
            return None, "needs Model face on"
        if not self.has_video:
            return None, "needs a video loaded"
        ct, cv = self._face_arrays()
        if ct is None or len(ct) == 0:
            return None, "no face tracked from this video (run extraction)"
        tp, names, vp = self.pred_face
        tp = np.asarray(tp, dtype=float)
        idx = {n: i for i, n in enumerate(self.au_names)}
        face_names = [n for n in names if n in idx and n not in HEAD_NAMES]
        head_names = [n for n in names if n in idx and n in HEAD_NAMES]
        if not face_names:
            return None, "the model's face values and the video's don't share names"
        # Only times where the video has a tracked face within 0.12 s.
        j = np.clip(np.searchsorted(ct, tp), 1, len(ct) - 1) if len(ct) > 1 else np.zeros(len(tp), int)
        near = np.minimum(np.abs(ct[j] - tp), np.abs(ct[np.maximum(j - 1, 0)] - tp)) if len(ct) > 1 else np.abs(ct[0] - tp)
        ok = near <= 0.12
        if not ok.any():
            return None, "the video's tracked face doesn't overlap the prediction"
        rows = [names.index(n) for n in face_names]
        P = np.asarray(vp, dtype=float)[rows][:, ok]
        C = np.array([np.interp(tp[ok], ct, cv[idx[n]]) for n in face_names])
        D = np.abs(P - C)
        data = {"t": tp[ok], "face_names": face_names, "face_per_name": D.mean(axis=1),
                "face_avg": float(D.mean()), "face_by_time": D.mean(axis=0), "n": int(ok.sum())}
        if head_names:
            hr = [names.index(n) for n in head_names]
            HP = np.asarray(vp, dtype=float)[hr][:, ok]
            HC = np.array([np.interp(tp[ok], ct, cv[idx[n]]) for n in head_names])
            data["head_deg"] = dict(zip(head_names, (np.abs(HP - HC).mean(axis=1) * 2 * HEAD_RANGE_DEG).tolist()))

        def va(kfs):
            if not kfs:
                return None
            kfs = sorted(kfs, key=lambda k: k["t"])
            return (np.array([k["t"] for k in kfs], float), np.array([k["v"] for k in kfs], float),
                    np.array([k["a"] for k in kfs], float))

        model = va(self.model_keyframes)
        if model is not None:
            mt, mv, ma = model
            for key, kfs in (("final", self.keyframes), ("face", self.face_keyframes)):
                ref = va(kfs)
                if ref is None:
                    continue
                rv, ra = np.interp(mt, ref[0], ref[1]), np.interp(mt, ref[0], ref[2])
                dv, da = np.abs(mv - rv), np.abs(ma - ra)
                dist = np.hypot(mv - rv, ma - ra)
                data[f"emo_{key}"] = {"t": mt, "dist": dist, "avg": float(dist.mean()),
                                      "v": float(dv.mean()), "a": float(da.mean())}
        return data, None

    def _update_output_diff(self):
        """Live numbers in the Emotion values panel: whole take, and here (at the playhead). Also redraws
        the timeline's Difference row when the numbers behind it changed (after an edit)."""
        if not hasattr(self, "diff_var"):
            return
        if not self.playing:
            try:
                series = self._diff_series()
                sig = tuple((k, round(float(v[1].sum()), 4)) for k, v in sorted(series.items()))
                if sig != getattr(self, "_diff_sig", None):
                    self._draw_diff_track()
            except Exception:
                pass
        now = time.perf_counter()
        if self.playing and now - getattr(self, "_diff_t", 0.0) < 0.3:
            return
        self._diff_t = now
        try:
            data, why = self._output_diff()
        except Exception as e:
            data, why = None, f"could not compare: {e}"
        if data is None:
            self.diff_var.set(why)
            self.diff_btn.configure(state="disabled")
            return

        def here(t, series):
            return float(np.interp(self.cur, t, series))

        lines = [f"face {data['face_avg']:.3f} (here {here(data['t'], data['face_by_time']):.3f})"]
        top = np.argsort(data["face_per_name"])[::-1][:3]
        lines.append("most off: " + ", ".join(f"{data['face_names'][i]} {data['face_per_name'][i]:.2f}" for i in top))
        for key, label in (("emo_final", "emotion vs final"), ("emo_face", "emotion vs face")):
            e = data.get(key)
            if e:
                lines.append(f"{label} {e['avg']:.2f} (here {here(e['t'], e['dist']):.2f})")
        if "emo_final" not in data and "emo_face" not in data:
            lines.append("emotion: no model emotion guess")
        self.diff_var.set("\n".join(lines))
        self.diff_btn.configure(state="normal")

    def _show_output_diff(self):
        """A fuller report in its own window."""
        data, why = self._output_diff()
        win = tk.Toplevel(self)
        win.title("Output difference")
        win.geometry("460x560")
        win.configure(bg=BG)
        txt = tk.Text(win, bg=BG, fg=TEXT, font=("Courier", 9), relief="flat", wrap="word")
        txt.pack(fill="both", expand=True, padx=12, pady=12)
        if data is None:
            txt.insert("end", f"Can't compare: {why}.")
            txt.configure(state="disabled")
            return
        out = ["Model face (from audio) compared with the loaded video.",
               f"Compared at {data['n']} model windows where the video has a tracked face.",
               "Face values are 0..1, compared before zero resting face, Rhubarb and Boost all.",
               "", f"FACE (mean absolute difference): {data['face_avg']:.3f}", ""]
        order = np.argsort(data["face_per_name"])[::-1]
        out += [f"  {data['face_names'][i]:<22}{data['face_per_name'][i]:.3f}" for i in order]
        if data.get("head_deg"):
            out += ["", "HEAD (mean difference, degrees)"]
            out += [f"  {n:<22}{d:.1f}" for n, d in data["head_deg"].items()]
        out += ["", "EMOTION (valence/arousal, -1..1)"]
        for key, label in (("emo_final", "model guess vs final emotion curve"),
                           ("emo_face", "model guess vs face guess from video")):
            e = data.get(key)
            if e:
                out += [f"  {label}:", f"    distance {e['avg']:.3f}   valence {e['v']:.3f}   arousal {e['a']:.3f}"]
        if "emo_final" not in data and "emo_face" not in data:
            out.append("  no model emotion guess (load a model and tick Use model)")
        txt.insert("end", "\n".join(out))
        txt.configure(state="disabled")

    def _update_playhead(self):
        self._update_source_badge()
        self._update_face_source_btn()  # stays right after loads/extraction, not only after mode changes
        if not getattr(self, '_model_info_done', False) and hasattr(self, 'model_info_var'):
            self._model_info_done = True
            self._update_model_info()
        lane_w = self._lane_w()
        x = (self.cur / self.duration) * lane_w if self.duration else 0
        self.timeline.coords(self.playhead_line, x, 24, x, self._y(UNF_ROW) + self._row_h(UNF_ROW))
        m, s = divmod(self.cur, 60)
        self.time_var.set(f"{int(m):02d}:{s:04.1f} / {self.duration:04.1f}s")
        if not self.playing:  # during playback _unity_loop sends on its own faster timer
            self._send_to_unity()

        # Keeps the circumplex's editable dot (and its selection ring on the
        # timeline) following the playhead on every click/scrub/tick - see
        # _sync_selected_keyframe()'s docstring for the bug this fixes.
        self._sync_selected_keyframe()  # also while scrubbing, not only while playing, so edits land at the playhead

        if self.keyframes:
            nk = _nearest_kf(self.keyframes, self.cur)
            self.emotion_var.set(f"{_emotion_name(nk['v'], nk['a'])}  ({nk['v']:.2f}, {nk['a']:.2f})")
        else:
            self.emotion_var.set("(no emotion data)")

        # Voice/face interpolate smoothly (see _interp_kf); text holds steady for its whole
        # word span instead (see _active_span_kf) - same reasoning as _update_reference_dots.
        voice_k = _interp_kf(self.voice_keyframes, self.cur)
        text_k = _active_span_kf(self.text_keyframes, self.cur)
        face_k = _interp_kf(self.face_keyframes, self.cur)  # shown in Model face too, to compare (not used there)
        model_k = _interp_kf(self.model_keyframes, self.cur)
        model_txt = f"{model_k['label'] or ''} ({model_k['v']:.2f},{model_k['a']:.2f})" if model_k else "- (train a model)"
        voice_txt = f"{voice_k['label'] or ''} ({voice_k['v']:.2f},{voice_k['a']:.2f})" if voice_k else "-"
        text_txt = f"{text_k['label'] or ''} ({text_k['v']:.2f},{text_k['a']:.2f})" if text_k else "-"
        face_txt = (f"{face_k['label'] or ''} ({face_k['v']:.2f},{face_k['a']:.2f})" if face_k
                    else "-")
        self.voice_guess_var.set(f"voice: {voice_txt}")
        self.text_guess_var.set(f"text: {text_txt}")
        self.face_guess_var.set(f"face: {face_txt}")
        facs_k = _interp_kf(getattr(self, "facs_keyframes", []), self.cur)
        self.facs_guess_var.set("facs: " + (f"{facs_k['label'] or ''} ({facs_k['v']:.2f},{facs_k['a']:.2f})"
                                            if facs_k else "-"))
        self.model_guess_var.set(f"model: {model_txt}")

        # Keeps the transcript highlight tracking the playhead as it moves/plays, not just
        # while actively hovering a text guess - suppressed mid-hover so a deliberate hover
        # (which may target an earlier/later word than "now") isn't immediately overwritten.
        if not self._hovering_text:
            self._highlight_word(self._active_word_index_at(self.cur))

        pts = self.facs_curves.get(self.active_au) if self.active_au else None
        if self._model_mode():
            name = self.active_au if self.active_au in self.pred_face[1] else self.pred_face[1][0]
            self.facs_var.set(f"{name}: {self._model_face_values_at(self.cur)[name]:.2f} (model face)")
        elif pts:
            near = pts[self._frame_index(pts, self.cur)]
            self.facs_var.set(f"{self.active_au}: {near[1]:.2f} @ {near[0]:.1f}s")
        else:
            self.facs_var.set("(no FACS data)")
        self._update_output_diff()

        self._ensure_playhead_visible(x, lane_w)

    def _ensure_playhead_visible(self, x, lane_w):
        """Auto-scrolls the timeline horizontally during playback so the
        playhead stays in view once zoomed in past the visible width."""
        if lane_w <= 0:
            return
        view_width = self.timeline.winfo_width() or 1
        view_left = self.timeline.canvasx(0)
        view_right = view_left + view_width
        if x < view_left or x > view_right:
            frac = max(0.0, min(1.0, (x - view_width / 2) / lane_w))
            self.timeline.xview_moveto(frac)

    # ------------------------------------------------------------ playback
    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.config(text="❚❚" if self.playing else "▶")
        if self.playing:
            if self.cur >= self.duration - 0.05:
                self.cur = 0.0
            self._start_audio_at(self.cur)
            self._play_t0, self._play_cur0 = time.perf_counter(), self.cur
            self._tick()
            self._ensure_unity_loop()
        else:
            self._stop_audio()

    def _stop_audio(self):
        if HAVE_SD:
            sd.stop()
        player = getattr(self, "_stretch_player", None)
        if player is not None:
            player.stop()
            self._stretch_player = None
        self._audio_pending = False

    def _play_time(self):
        """Where playback is now: the time it started from plus the clock time since, times the speed. While the
        time-stretched sound is still getting ready (a fraction of a second) the clock waits for it."""
        if getattr(self, "_audio_pending", False):
            return self._play_cur0
        return self._play_cur0 + (time.perf_counter() - self._play_t0) * getattr(self, "play_speed", 1.0)

    def _stretched_audio_started(self):
        # called from the stretch player's thread the moment the sound starts: start the clock right then
        self._play_t0 = time.perf_counter()
        self._audio_pending = False

    def _on_speed_change(self, value):
        """Speed slider moved: playback carries on from where it is at the new speed. The sound is restarted
        at the new speed when the slider is let go (restarting it on every step of a drag would stutter)."""
        speed = float(value)
        if speed == getattr(self, "play_speed", 1.0):
            return
        if self.playing:
            self.cur = self._play_time()
            self._play_t0, self._play_cur0 = time.perf_counter(), self.cur
        self.play_speed = speed
        if self.playing and not getattr(self, "_speed_dragging", False):
            self._restart_audio_at_speed()

    def _restart_audio_at_speed(self):
        if self.playing:
            self.cur = self._play_time()
            self._start_audio_at(self.cur)
            self._play_t0, self._play_cur0 = time.perf_counter(), self.cur

    def _step_frame(self, direction):
        """Previous / next frame buttons: pause and move the playhead one video frame (1/fps s) back or on."""
        if self.playing:
            self.toggle_play()
        step = 1.0 / (self.fps or 25.0)
        self.cur = max(0.0, min(self.duration, round(self.cur / step) * step + direction * step))
        self._render_video_at(self.cur)
        self._update_playhead()

    def _start_audio_at(self, t):
        """Plays the audio from time t (not from the start), so it matches the playhead. At another speed the
        sound is time-stretched with its pitch kept ("Keep pitch", see stretch_audio), or else simply resampled,
        so its pitch goes down or up with it. Only the sound played here changes; the take's audio never does."""
        if not (HAVE_SD and self.has_audio):
            return
        try:
            self._stop_audio()
            data = self.audio_samples[int(t * self.audio_sr):]
            speed = getattr(self, "play_speed", 1.0)
            keep = getattr(self, "keep_pitch_var", None)
            if speed != 1.0 and len(data) > 1 and keep is not None and keep.get():
                from .stretch_audio import HAVE_AUDIOTSM, StretchPlayer
                if HAVE_AUDIOTSM:
                    self._audio_pending = True
                    self._stretch_player = StretchPlayer(data, self.audio_sr, speed,
                                                         on_started=self._stretched_audio_started)
                    return
                self.status_var.set("Keep pitch needs the audiotsm package (pip install audiotsm) - "
                                    "playing with the pitch changed instead.")
            if speed != 1.0 and len(data) > 1:
                n_out = max(1, int(len(data) / speed))
                pos = np.linspace(0, len(data) - 1, n_out)
                idx = np.arange(len(data))
                data = (np.interp(pos, idx, data) if data.ndim == 1 else
                        np.column_stack([np.interp(pos, idx, data[:, c]) for c in range(data.shape[1])]))
                data = data.astype(np.float32)
            sd.play(data, self.audio_sr)
        except Exception as e:
            self.status_var.set(f"Audio playback failed: {e}")

    def _tick(self):
        if not self.playing:
            return
        # Wall-clock time, not "+1 frame per tick": ticks run late when drawing is slow, which made
        # the video fall behind the audio. The video now jumps to wherever the clock says it is.
        self.cur = self._play_time()
        if self.cur > self.duration:
            self.cur = 0.0
            self.playing = False
            self.play_btn.config(text="▶")
            self._stop_audio()
        self._render_video_at(self.cur)
        self._update_playhead()
        if self.playing:
            self.after(int(1000 / self.fps), self._tick)

    # ------------------------------------------------------------ settings
    def open_settings_dialog(self):
        SettingsDialog(self, on_saved=self._on_settings_saved)

    def _sync_window_hop(self):
        """A loaded, enabled model fixes the window/hop (a take analysed any other way would not match it),
        so they follow the model and show read-only. Otherwise one editable Window box, hop = half of it."""
        meta = None
        try:
            path = self._model_file()
            if self._model_enabled() and os.path.exists(path):
                if getattr(self, "_knn_model", None) is None or getattr(self, "_knn_model_mtime", None) != os.path.getmtime(path):
                    self._load_model_object()
                meta = getattr(self._knn_model, "meta", None) or None
        except Exception:
            meta = None
        self.wh_label.pack_forget()
        self.wh_box.pack_forget()
        if meta and "window" in meta and "hop" in meta:
            st = load_settings()
            if (st["window_seconds"], st["hop_seconds"]) != (meta["window"], meta["hop"]):
                st["window_seconds"], st["hop_seconds"] = meta["window"], meta["hop"]
                save_settings(st)
            self.window_var.set(str(meta["window"]))
            self.hop_var.set(str(meta["hop"]))
            self.wh_label_var.set(f"Window {meta['window']} s, every {meta['hop']} s (from model)")
            self.wh_label.pack(side="left", padx=(14, 0))
        else:
            self.wh_box.pack(side="left", padx=(14, 0))

    def _apply_window_hop(self, event=None):
        """
        Persists the Window/Hop fields (moved here from the Settings dialog -
        see settings_dialog.py's docstring) to settings.json on Enter/focus-out,
        so the next recording or "Re-run extraction..." (both call
        load_settings() fresh) picks them up immediately without a separate
        Save button. Invalid input reverts the fields to the last-saved value
        instead of silently keeping something recording/re-extraction would
        reject later.
        """
        try:
            window = float(self.window_var.get().strip())
            if window <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid window", "Window must be a positive number.", parent=self)
            self.window_var.set(str(load_settings()["window_seconds"]))
            return
        hop = round(window / 2, 3)
        settings = load_settings()
        if (settings["window_seconds"], settings["hop_seconds"]) == (window, hop):
            return
        settings["window_seconds"] = window
        settings["hop_seconds"] = hop
        save_settings(settings)
        self.hop_var.set(str(hop))
        self.status_var.set(f"Window set to {window}s (hop {hop}s).")
        self._update_model_info()

    # ------------------------------------------------------------ transcript
    def realign_transcript(self):
        """
        Re-runs Whisper in alignment mode using whatever is currently typed
        in the transcript box as the reference script - fixes a mis-heard
        word by retiming the *correct* wording onto the audio, rather than
        just editing text that no longer matches its own timestamps. This
        reprocesses the audio (loads Whisper if not already cached), so it
        runs on a background thread like recording does.
        """
        if not self.args.audio or not os.path.exists(self.args.audio):
            messagebox.showerror("No audio", "No audio loaded.", parent=self)
            return
        reference_text = self.transcript_text.get("1.0", "end").strip()
        if not reference_text:
            messagebox.showerror("Empty transcript", "Type or paste the correct script text first.", parent=self)
            return
        self.status_var.set("Re-aligning...")
        self._bg_thread(target=self._realign_worker, args=(reference_text,), daemon=True).start()

    def _realign_worker(self, reference_text):
        settings = load_settings()
        try:
            transcript = transcribe_or_align(self.args.audio, reference_text=reference_text,
                                              model_size=settings["whisper_model"])
            # Re-alignment gives every word a new start/end, so the text-emotion guess - which is
            # keyed entirely off those word timestamps (see text_emotion.analyze_words) - has to be
            # recomputed against them too, not left pointing at the old timing. Done here on the
            # background thread since it's the same kind of work as the alignment call itself.
            text_rows = text_emotion.analyze_words(transcript, nrc_vad_lexicon_path=settings.get("nrc_vad_lexicon_path"))
        except Exception as e:
            self.after(0, self.status_var.set, f"Re-alignment failed: {e}")
            return
        self.after(0, self._apply_realigned_transcript, transcript, text_rows)

    def _apply_realigned_transcript(self, transcript, text_rows):
        self.transcript = transcript
        self._hovering_text = False  # any hover captured against the old word timings is now stale

        # Keep the text-emotion guess in sync with the newly-retimed words: re-derive
        # text_keyframes in memory, and if a CSV for this take already exists (or one can be
        # named for it), overwrite it too so the guess doesn't quietly revert to the pre-alignment
        # version next time this take is reopened.
        self.text_keyframes = _keyframes_from_va_rows(text_rows)
        self.has_text_emotion = bool(self.text_keyframes)
        if text_rows:
            csv_path = getattr(self.args, "text_emotion_csv", None)
            if not csv_path:
                base = Path(self.args.transcript_json or self.args.audio or self.args.video)
                csv_path = str(base.parent / (base.stem.replace("_transcript", "") + "_text_emotion.csv"))
            save_va_curve_csv(csv_path, text_rows)
            self.args.text_emotion_csv = csv_path

        # The text feeds the emotion KNN (and through it the face KNN), so the model's guess is redone
        # from the corrected, re-timed words.
        if self._fresh_valid():
            self._fresh_voice["text_rows"] = text_rows
            self._recompute_model_emotion_fresh()
            if self.model_face_var.get():
                self._predict_face(quiet=True)
        elif getattr(self, "_knn_model", None) is not None and self.model_keyframes:
            self._load_model_emotion()

        self._update_info_labels()
        # The transcript's word timings just changed, so the timeline's text-guess bars, the
        # circumplex's editable/reference dots and the transcript highlight all need a full
        # refresh right away - previously only _update_info_labels() ran here, which left the
        # timeline showing bars from the *old* alignment and the highlight stuck wherever it was
        # before re-aligning, until some unrelated click/scrub happened to force a redraw.
        self._draw_timeline()
        self._update_circumplex()
        self._update_playhead()

        ratio = transcript.get("match_ratio")
        msg = "Re-aligned."
        if ratio is not None and ratio < 0.8:
            msg += f" Only {ratio:.0%} matches the script."
        self.status_var.set(msg)

    # ------------------------------------------------------------ recording
    def open_record_dialog(self):
        RecordDialog(self, on_start=self.start_recording)

    def start_recording(self, out_name, reference_text, camera_index, device_index, seconds):
        self.status_var.set("Starting recording...")
        self._bg_thread(
            target=self._record_worker,
            args=(out_name, reference_text, camera_index, device_index, seconds),
            daemon=True,
        ).start()

    def _record_worker(self, out_name, reference_text, camera_index, device_index, seconds):
        # Runs on a background thread - record_video()'s cv2 window loop must not block the
        # Tkinter mainloop. Tkinter itself is not thread-safe, so every widget update coming
        # out of this thread goes through self.after(0, ...) to run on the main thread instead.
        settings = load_settings()  # re-read fresh so a Settings-dialog change takes effect immediately
        try:
            result = run_enrollment_take(
                out_name=out_name,
                out_dir="recordings",
                camera_index=camera_index,
                device=device_index,
                seconds=seconds,
                reference_text=reference_text,
                window=settings["window_seconds"],
                hop=settings["hop_seconds"],
                whisper_model=settings["whisper_model"],
                openface_exe=settings["openface_exe"],
                skip_ser=settings["skip_ser"],
                skip_facs=settings["skip_facs"],
                skip_audio_features=settings["skip_audio_features"],
                skip_text_emotion=settings["skip_text_emotion"],
                nrc_vad_lexicon_path=settings["nrc_vad_lexicon_path"],
                skip_face_emotion=settings["skip_face_emotion"],
                hsemotion_model=settings["hsemotion_model"],
                face_sample_fps=settings["face_sample_fps"],
                on_status=lambda msg: self.after(0, self.status_var.set, msg),
            )
        except Exception as e:
            self.after(0, self.status_var.set, f"Recording failed: {e}")
            return
        if result.get("discarded"):
            self.after(0, self.status_var.set, f"Take '{out_name}' discarded (pressed 'q') - nothing saved.")
            return
        self.after(0, self._load_take, result)

    # ------------------------------------------------------------ re-extraction
    def rerun_extraction(self):
        """
        Re-runs every automatic pass (SER, OpenFace, openSMILE, face-emotion,
        text-emotion) on the take that's already loaded, using whatever is
        currently saved in Settings - for when a setting was changed (a
        different Whisper size, a new OpenFace path, window/hop, a skip
        toggle, HSEmotion's model) after this take was first recorded, without
        having to record it all over again. The transcript is left alone
        (reused as-is) unless "Re-align to audio" is used separately.

        Overwrites this take's existing auto-generated CSVs, so it asks first.
        """
        if not (self.args.video or self.args.audio) or (self.args.video and not os.path.exists(self.args.video)):
            messagebox.showerror("No take loaded", "Open a take first.", parent=self)
            return
        if not self.args.audio or not os.path.exists(self.args.audio):
            messagebox.showerror("No audio", "No audio file to process.", parent=self)
            return
        name = os.path.splitext(os.path.basename(self.args.video or self.args.audio))[0]
        self._rerun_target = None
        if self._raw_load:
            # Loaded with "Load existing take" (media only): never touch an existing project or its files -
            # the analysis is saved as a new take next to the media instead.
            d = os.path.dirname(os.path.abspath(self.args.video or self.args.audio)) or "."
            new = name
            if os.path.exists(os.path.join(d, f"{name}.faceanim")):
                new, i = f"{name}_analysis", 2
                while os.path.exists(os.path.join(d, f"{new}.faceanim")):
                    new, i = f"{name}_analysis_{i}", i + 1
            self._rerun_target = (d, new)
            # nothing existing is overwritten here, so no question: just say where it goes
            self.status_var.set(f"Analysing - saving as a new take, '{new}.faceanim'"
                                + (f" (the existing '{name}.faceanim' is not touched)." if new != name else "."))
        else:
            msg = (f"Re-run analysis on '{name}'?\n\nThis overwrites its emotion, FACS and audio-feature files. "
                   "Your saved corrections and the transcript are kept.")
            if not messagebox.askyesno("Run extraction", msg, parent=self):
                return
            self.status_var.set("Running extraction...")
        self._bg_thread(target=self._rerun_extraction_worker, daemon=True).start()

    def _rerun_extraction_worker(self):
        settings = load_settings()
        target = getattr(self, "_rerun_target", None)
        try:
            result = reprocess_take(
                video_path=self.args.video or None,
                audio_path=self.args.audio,
                out_dir=target[0] if target else None, out_name=target[1] if target else None,
                transcript=self.transcript,
                window=settings["window_seconds"],
                hop=settings["hop_seconds"],
                whisper_model=settings["whisper_model"],
                openface_exe=settings["openface_exe"],
                skip_ser=settings["skip_ser"],
                skip_facs=settings["skip_facs"],
                skip_audio_features=settings["skip_audio_features"],
                skip_text_emotion=settings["skip_text_emotion"],
                nrc_vad_lexicon_path=settings["nrc_vad_lexicon_path"],
                skip_face_emotion=settings["skip_face_emotion"],
                hsemotion_model=settings["hsemotion_model"],
                face_sample_fps=settings["face_sample_fps"],
                on_status=lambda msg: self.after(0, self.status_var.set, msg),
            )
        except Exception as e:
            self.after(0, self.status_var.set, f"Re-extraction failed: {e}")
            return
        name = target[1] if target else os.path.splitext(os.path.basename(self.args.video or self.args.audio))[0]
        self.after(0, self._load_take, result, f"Analysed: {name}")

    def train_model(self):
        """Trains the personalized KNN (voice features + corrected emotion -> 52 blendshapes) on the
        takes you pick and saves it under the name you choose (it then becomes the active model). Takes with no saved emotion
        corrections or no blendshape file are skipped and listed in the result."""
        start_dir = os.path.dirname(os.path.abspath(self.args.video)) if self.args.video else "."
        paths = filedialog.askopenfilenames(
            title="Choose takes to train on",
            initialdir=start_dir, filetypes=[("Take projects", "*.faceanim"), ("All files", "*.*")])
        if not paths:
            return
        from datetime import datetime
        os.makedirs("models", exist_ok=True)
        # the name says which learners are used (from Settings), e.g. model_20261123_0250_gp-gp_ctx2.joblib
        st = load_settings()
        emo_k = {"gp": "gp"}.get(st.get("emotion_model_kind"), "knn")
        face_k = {"gp": "gp"}.get(st.get("face_model_kind"), "knn")
        ctx = int(st.get("context_windows") or 0)
        kinds = f"{emo_k}-{face_k}" + (f"_ctx{ctx}" if ctx else "")
        out = filedialog.asksaveasfilename(
            title="Save model as",
            initialdir=os.path.abspath("models"), initialfile=f"model_{datetime.now():%Y%m%d_%H%M}_{kinds}.joblib",
            defaultextension=".joblib", filetypes=[("Trained models", "*.joblib")])
        if not out:
            return
        self.status_var.set(f"Training on {len(paths)} take(s)...")
        self._bg_thread(target=self._train_model_worker, args=(list(paths), out), daemon=True).start()

    def _train_model_worker(self, paths, out):
        try:
            from ..models.personalized_knn import train_from_projects
            _st = load_settings()
            model, report = train_from_projects(paths, rhubarb_input=False,
                                                blend_targets=False)
            if model is not None:
                os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
                model.save(out)
        except ImportError as e:
            self.after(0, self.status_var.set, f"Training needs scikit-learn and joblib: {e}")
            return
        except Exception as e:
            self.after(0, self.status_var.set, f"Training failed: {e}")
            return
        lines = [f"Used {n} windows from {name}" for name, n in report["used"]]
        lines += [f"Skipped: {reason}" for reason in report["skipped"]]
        if model is None:
            summary = "Nothing trained - no usable takes."
            self.after(0, self.status_var.set, summary)
        else:
            summary = f"Trained on {report['rows']} windows from {len(report['used'])} take(s).\nSaved to {out}"
            hc = report.get("head_check")
            if hc:
                summary += (f"\nHead movement, unseen-take error: model {hc['model']:.3f}, "
                            f"head held still {hc['still']:.3f} "
                            f"({'model is better' if hc['model'] < hc['still'] else 'no better than holding still'}).")
            for note in report.get("notes") or []:
                summary += f"\nNote: {note}"
            self.after(0, self.status_var.set, f"Trained on {report['rows']} windows.")
            self.after(0, self._set_model_path, out)  # the freshly trained model becomes the active one
        self.after(0, lambda: messagebox.showinfo("Train model", summary + "\n\n" + "\n".join(lines), parent=self))

    def _after_train(self):
        """Refreshes the "model" emotion guess from the freshly trained model (the final curve you may
        already be editing is left alone; reload the take to re-seed it from the model)."""
        self._load_model_emotion(force_reload=True)
        self._update_model_info()
        self._draw_timeline()
        self._update_circumplex()
        self._update_playhead()

    def _extract_new_video_worker(self, video_path):
        """Runs every automatic pass on a video that has no analysis yet (see open_existing_take).
        Pulls the audio out of the video with ffmpeg first if there's no sibling .wav."""
        import subprocess
        from ..config import SAMPLE_RATE
        status = lambda msg: self.after(0, self.status_var.set, msg)
        audio_path = os.path.splitext(video_path)[0] + ".wav"
        try:
            if not os.path.exists(audio_path):
                status("Extracting audio from video (ffmpeg)...")
                proc = subprocess.run(
                    ["ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                     "-acodec", "pcm_s16le", audio_path],
                    capture_output=True, text=True)
                if proc.returncode != 0 or not os.path.exists(audio_path):
                    tail = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
                    raise RuntimeError(f"could not extract audio (does the video have a sound track, "
                                       f"and is ffmpeg on PATH?): {tail[0]}")
            settings = load_settings()
            result = reprocess_take(
                video_path=video_path, audio_path=audio_path, transcript=None,
                window=settings["window_seconds"], hop=settings["hop_seconds"],
                whisper_model=settings["whisper_model"], openface_exe=settings["openface_exe"],
                skip_ser=settings["skip_ser"], skip_facs=settings["skip_facs"],
                skip_audio_features=settings["skip_audio_features"],
                skip_text_emotion=settings["skip_text_emotion"],
                nrc_vad_lexicon_path=settings["nrc_vad_lexicon_path"],
                skip_face_emotion=settings["skip_face_emotion"],
                hsemotion_model=settings["hsemotion_model"],
                face_sample_fps=settings["face_sample_fps"],
                on_status=status,
            )
        except Exception as e:
            status(f"Extraction failed: {e}")
            return
        name = os.path.splitext(os.path.basename(video_path))[0]
        self.after(0, self._load_take, result, f"Extracted and loaded: {name}")

    def _load_take(self, result, status_msg=None):
        """
        Reloads every track from a run_enrollment_take()/reprocess_take() result
        dict (both write a .faceanim manifest - see open_project for the read
        path). Tracks are always set from the result, including to empty when a
        pass was skipped/failed this run, so re-running extraction with a pass
        newly turned off actually clears its track instead of leaving stale data
        from a previous run on screen.
        """
        self._raw_load = False
        self._fresh_voice = None
        self._project_file = str(result["project_file"]) if result.get("project_file") else None
        self.args.video = str(result["video"]) if result.get("video") else None
        self.args.audio = str(result["audio"])
        self.args.emotion_csv = str(result["emotion_csv"]) if result.get("emotion_csv") else None
        self.args.facs_csv = str(result["facs_csv"]) if result.get("facs_csv") else None
        self.args.audio_features_csv = str(result["audio_features_csv"]) if result.get("audio_features_csv") else None
        self.args.blendshapes_csv = str(result["blendshapes_csv"]) if result.get("blendshapes_csv") else None
        self.args.text_emotion_csv = str(result["text_emotion_csv"]) if result.get("text_emotion_csv") else None
        self.args.face_emotion_csv = str(result["face_emotion_csv"]) if result.get("face_emotion_csv") else None
        self.args.transcript_json = str(result["transcript_json"]) if result.get("transcript_json") else None

        self._load_video(self.args.video)
        self._load_audio(self.args.audio)
        self._load_voice_emotion(self.args.emotion_csv)
        self._load_facs(self._face_csv(self.args.blendshapes_csv, self.args.facs_csv))
        self._load_text_emotion(self.args.text_emotion_csv)
        self._load_face_emotion(self.args.face_emotion_csv)
        self._seed_final_keyframes()
        self._load_transcript(self.args.transcript_json)

        self.cur = 0.0
        self._update_info_labels()
        self._draw_timeline()
        self._auto_fit()
        self._update_circumplex()
        self._render_video_at(0.0)
        self._update_playhead()
        self.status_var.set(status_msg or f"Loaded new take: {os.path.basename(self.args.video or self.args.audio)}")

    # ------------------------------------------------------------ project / existing take
    def open_project(self):
        """Browse for a .faceanim project manifest - the normal way to open a take,
        since it already knows every sibling file (and any saved corrections)."""
        path = filedialog.askopenfilename(
            title="Open project",
            filetypes=[("Face animation project", "*.faceanim"), ("All files", "*.*")],
        )
        if not path:
            return
        self._open_project_path(path)

    def _open_project_path(self, path):
        try:
            manifest = load_project_file(path)
        except Exception as e:
            messagebox.showerror("Could not open project", str(e), parent=self)
            return

        had_edits = self._apply_project_manifest(manifest)
        self._project_file = path

        self.cur = 0.0
        self._update_info_labels()
        self._draw_timeline()
        self._auto_fit()
        self._update_circumplex()
        self._render_video_at(0.0)
        self._update_playhead()

        corrected = " (with corrections)" if had_edits else ""
        self.status_var.set(f"Opened project: {manifest.get('name', os.path.basename(path))}{corrected}")

    # ------------------------------------------------------- raw loading (picture + sound only)
    def _finish_raw_load(self, video, audio, msg):
        """Loads ONLY the media: the picture (if any) and the sound. No analysis files, no saved
        corrections, no project - those come from "Open project". Everything derived from the audio
        (voice emotion, features) is made fresh when needed (see Model face)."""
        self._raw_load = True
        self._fresh_voice = None
        self._project_file = None
        self.args.video = video
        self.args.audio = audio
        for attr in ("emotion_csv", "facs_csv", "audio_features_csv", "blendshapes_csv",
                     "text_emotion_csv", "face_emotion_csv", "transcript_json"):
            setattr(self.args, attr, None)
        if hasattr(self, "model_face_var"):
            self.model_face_var.set(False)
        self._load_video(video)
        self._load_audio(audio)
        self._load_voice_emotion(None)
        self._load_facs(None)
        self._load_text_emotion(None)
        self._load_face_emotion(None)
        self._seed_final_keyframes()
        self._load_transcript(None)
        self.cur = 0.0
        self._update_info_labels()
        self._draw_timeline()
        self._auto_fit()
        self._update_circumplex()
        self._render_video_at(0.0)
        self._update_playhead()
        self.status_var.set(msg)

    def _ensure_wav(self, source, wav):
        """Makes a 16 kHz mono wav from source's sound track (ffmpeg) unless wav already exists."""
        import subprocess
        from ..config import SAMPLE_RATE
        if os.path.exists(wav):
            return
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", source, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-acodec", "pcm_s16le", wav], capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(wav):
            tail = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
            raise RuntimeError(f"could not read the sound (does the file have a sound track, and is ffmpeg on PATH?): {tail[0]}")

    def _raw_load_worker(self, video, audio_source, wav, msg):
        try:
            self.after(0, self.status_var.set, "Reading the sound (ffmpeg)...")
            self._ensure_wav(audio_source, wav)
        except Exception as e:
            self.after(0, self.status_var.set, f"Load failed: {e}")
            return
        self.after(0, self._finish_raw_load, video, wav, msg)

    def _open_audio_only(self, path):
        """Audio-only load: just the sound of a file (video or audio), converted to
        "<name>_audio.wav" next to it. No picture, no analysis files, no project."""
        base = os.path.splitext(path)[0]
        wav = base + ("" if base.endswith("_audio") else "_audio") + ".wav"
        self.status_var.set(f"Loading audio from '{os.path.basename(path)}'...")
        self._bg_thread(target=self._raw_load_worker, args=(
            None, path, wav, "Loaded audio only."),
            daemon=True).start()

    def open_existing_take(self):
        """
        Loads a recording as plain media: the video's picture and its sound, and NOTHING else - no
        analysis files, saved corrections, transcript or face data from earlier runs, even if they sit
        next to the file. Use "Open project" to bring back a take with its analysis and corrections.
        (A recorded take's sound lives in its own "<name>.wav" next to the video; that is the media's
        sound, so it is used. Otherwise the sound is extracted from the video's own sound track.)
        An audio file, or a video with "audio only" ticked, loads as sound only (no picture).
        """
        path = filedialog.askopenfilename(
            title="Open recording",
            filetypes=[("Video or audio", "*.mp4 *.avi *.mov *.mkv *.webm *.wav *.mp3 *.m4a *.flac *.ogg *.aac"),
                       ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                       ("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg *.aac"),
                       ("All files", "*.*")],
        )
        if not path:
            return
        if self.audio_only_var.get() or os.path.splitext(path)[1].lower() in (
                ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"):
            self._open_audio_only(path)
            return
        wav = os.path.splitext(path)[0] + ".wav"
        name = os.path.basename(path)
        self.status_var.set(f"Loading '{name}'...")
        self._bg_thread(target=self._raw_load_worker, args=(
            path, path, wav, f"Loaded '{name}'."), daemon=True).start()

    # -------------------------------------------------------------- saving
    def _take_dir_and_name(self):
        """Where a take's own files live and its base name - edits save next to the
        take itself (so two different takes' edits can never collide/overwrite each
        other), falling back to --out only when no take is loaded at all."""
        source = self.args.video or self.args.audio
        if source:
            d = os.path.dirname(os.path.abspath(source)) or "."
            name = os.path.splitext(os.path.basename(source))[0]
            return d, name
        return os.path.abspath(self.args.out or "edits"), "session"

    def save_edits(self):
        """
        Saves hand-corrections next to the take (as "<name>_emotion_keyframes.json",
        "<name>_facs_edited.csv", "<name>_transcript_edited.json" - only whichever
        actually have data) and writes/updates that take's "<name>.faceanim" manifest
        to point at them, so reopening this take (Open project...) picks up exactly
        what was saved here instead of the original automatic guess.
        """
        try:
            d0, name0 = self._take_dir_and_name()
            if self._project_file:  # the project that is open (e.g. "<take>_analysis"), not the video's name
                d0 = os.path.dirname(os.path.abspath(self._project_file)) or d0
                name0 = os.path.splitext(os.path.basename(self._project_file))[0]
            chosen = filedialog.asksaveasfilename(
                title="Save edits as", initialdir=d0, initialfile=f"{name0}.faceanim",
                defaultextension=".faceanim", filetypes=[("Take project", "*.faceanim")], parent=self)
            if not chosen:
                return
            d = os.path.dirname(os.path.abspath(chosen))
            name = os.path.splitext(os.path.basename(chosen))[0]
            os.makedirs(d, exist_ok=True)
            saved = []

            emotion_path = os.path.join(d, f"{name}_emotion_keyframes.json")
            for k in self.keyframes:  # names follow the current values (see _emotion_name)
                k["label"] = _emotion_name(k["v"], k["a"])
            save_keyframes_json(emotion_path, self.keyframes)
            saved.append(os.path.basename(emotion_path))

            facs_edited_path = None
            if self.au_names and any(self.facs_curves.get(au) for au in self.au_names):
                is_bs = "jawOpen" in self.au_names  # blendshapes and AUs get separate edit files
                facs_edited_path = os.path.join(d, f"{name}_{'blendshapes' if is_bs else 'facs'}_edited.csv")
                save_facs_csv(facs_edited_path, self.au_names, self.facs_curves)
                saved.append(os.path.basename(facs_edited_path))

            # Sync whatever is currently typed in the transcript box, even if the
            # practitioner only fixed a typo and never hit "Re-align to audio" -
            # word-level timestamps stay from the last real transcription/alignment
            # in that case (only Re-align retimes them), but the wording is saved.
            edited_text = self.transcript_text.get("1.0", "end").strip()
            transcript_edited_path = None
            if self.transcript is not None:
                self.transcript["text"] = edited_text
                transcript_edited_path = os.path.join(d, f"{name}_transcript_edited.json")
                save_transcript_json(transcript_edited_path, self.transcript)
                saved.append(os.path.basename(transcript_edited_path))
            elif edited_text:
                self.transcript = {"text": edited_text, "words": [], "mode": "manual"}
                transcript_edited_path = os.path.join(d, f"{name}_transcript_edited.json")
                save_transcript_json(transcript_edited_path, self.transcript)
                saved.append(os.path.basename(transcript_edited_path))

            project_path = os.path.join(d, f"{name}.faceanim")
            link = {k: getattr(self.args, k, None) for k in (
                "emotion_csv", "facs_csv", "audio_features_csv", "blendshapes_csv",
                "text_emotion_csv", "face_emotion_csv", "transcript_json")}
            if self._raw_load and os.path.exists(project_path):
                # A media-only load knows nothing of the earlier analysis; keep the existing project's links.
                old = load_project_file(project_path)
                link = {k: v or old.get(k) for k, v in link.items()}
            save_project_file(
                project_path,
                video=self.args.video, audio=self.args.audio,
                emotion_csv=link["emotion_csv"], facs_csv=link["facs_csv"],
                audio_features_csv=link["audio_features_csv"],
                blendshapes_csv=link["blendshapes_csv"],
                text_emotion_csv=link["text_emotion_csv"], face_emotion_csv=link["face_emotion_csv"],
                transcript_json=link["transcript_json"],
                edits={
                    "emotion_keyframes_json": emotion_path,
                    ("blendshapes_edited_csv" if facs_edited_path and "_blendshapes_edited" in facs_edited_path
                     else "facs_edited_csv"): facs_edited_path,
                    "transcript_edited_json": transcript_edited_path,
                },
            )
            saved.append(os.path.basename(project_path))
            self._project_file = project_path

            self.status_var.set(f"Saved {', '.join(saved)} -> {d}")
        except Exception as e:
            self.status_var.set(f"Save failed: {e}")
            messagebox.showerror("Save failed", str(e), parent=self)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default=None,
                    help="open a .faceanim project manifest directly (overrides the flags below)")
    p.add_argument("--video", default=None, help="path to recorded .mp4")
    p.add_argument("--audio", default=None, help="path to recorded .wav")
    p.add_argument("--emotion-csv", default=None, help="*_emotion_curve.csv from analyze_windows()")
    p.add_argument("--facs-csv", default=None, help="generic time,AU1,AU4,... CSV")
    p.add_argument("--audio-features-csv", default=None, help="*_audio_features.csv (not shown, kept for the manifest)")
    p.add_argument("--text-emotion-csv", default=None, help="*_text_emotion.csv (reference marker only)")
    p.add_argument("--face-emotion-csv", default=None, help="*_face_emotion.csv (reference marker only)")
    p.add_argument("--transcript-json", default=None, help="*_transcript.json from transcribe_or_align()")
    p.add_argument("--out", default="edits", help="fallback directory for saved edits when no take is loaded")
    return p.parse_args()


def main():
    args = parse_args()
    app = EnrollmentPanel(args)
    app.mainloop()


if __name__ == "__main__":
    main()
