"""
Shared constants used across the pipeline.

Centralizing these avoids the same literal (sample rate, model path, UDP
address, SpeechBrain source string) being copied into multiple scripts and
drifting out of sync when one copy gets changed.

Anything a practitioner might reasonably want to change per-machine (model
sizes, tool paths, window lengths) also lives in DEFAULT_SETTINGS below and
can be overridden without touching code via settings.json (see
load_settings/save_settings) - the panel's Settings dialog reads and writes
that file. Constants above DEFAULT_SETTINGS are not meant to be end-user
tunable (sample rate, UDP address) and stay plain module constants.
"""

import json
import os
from pathlib import Path

# SpeechBrain's wav2vec2 models (and most speech models generally) expect
# 16kHz mono audio.
SAMPLE_RATE = 16000

# Path to the MediaPipe Face Landmarker task file (52 blendshapes + head pose).
# Downloaded automatically by scripts/download_models.py from MEDIAPIPE_MODEL_URL.
DEFAULT_MEDIAPIPE_MODEL_PATH = "face_landmarker_v2_with_blendshapes.task"
MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Head pose is stored next to the blendshapes as three 0..1 values, 0.5 = the take's typical pose,
# +-HEAD_RANGE_DEG degrees mapping to 0 / 1. Unity gets them back as degrees ("HeadRotation:pitch,yaw,roll").
HEAD_NAMES = ("HeadPitch", "HeadYaw", "HeadRoll")
HEAD_RANGE_DEG = 30.0

# UDP target for streaming live blendshape/head-pose data into Unity.
DEFAULT_UDP_IP = "127.0.0.1"
DEFAULT_UDP_PORT = 9000

# SpeechBrain speech-emotion-recognition model used for auto-mapping an
# emotion curve during enrollment (4-class: neutral/happy/sad/angry).
SPEECHBRAIN_SER_SOURCE = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"

# Where the practitioner-editable settings file lives (project root).
# Not committed to git - it's a local-machine preference file, not source.
SETTINGS_PATH = Path(os.environ.get("FACEPIPELINE_SETTINGS", "settings.json"))

# Defaults for everything the Settings dialog (facepipeline/panel/settings_dialog.py)
# can change. load_settings() layers settings.json on top of this dict, so a
# fresh checkout with no settings.json yet still works.
DEFAULT_SETTINGS = {
    # Speech-to-text
    "whisper_model": "base",  # tiny/base/small/medium/large

    # What the personalized model predicts / what extraction records per take:
    # "blendshapes" (52 MediaPipe blendshapes, default) or "action_units"
    # (OpenFace AUs). Only the chosen one is extracted.
    "face_target": "blendshapes",

    # Facial Action Units (optional: OpenFace 2.2.0 prebuilt binary; set OPENFACE_EXE or via Settings)
    "openface_exe": os.environ.get("OPENFACE_EXE"),

    # Rhubarb Lip Sync executable (download the release from github.com/DanielSWolf/rhubarb-lip-sync)
    "rhubarb_exe": os.environ.get("RHUBARB_EXE"),
    # Which trained model file the panel uses (None = models/personalized_knn.joblib). Set from the panel.
    "model_path": None,
    # Training: give the model the Rhubarb mouth shapes as an input, and/or blend Rhubarb into the
    # face targets (at the per-keyframe strengths) before training.
    "rhubarb_as_input": False,
    "rhubarb_blend_targets": False,

    # Shared sliding-window convention for every per-window pass (SER,
    # openSMILE audio features, text-emotion, face-emotion) so their outputs
    # land on the same timestamps and can be overlaid/compared directly.
    "window_seconds": 0.5,
    "hop_seconds": 0.25,
    # Speech emotion hears more than one window: this many seconds of sound centred on each window
    # (speech-emotion models are trained on whole utterances, and 0.5 s is often less than a word).
    # Its guess still lands on the window's own time. Set it to the window length for the old behaviour.
    "ser_context_seconds": 0.75,
    # Transcribe the words (Whisper) during analysis. Off = no transcript and no word-based emotion
    # (quicker; the model then gets "no text information"). The panel's "Transcribe" tick.
    "transcribe": False,

    # Which learners Train model uses (stored in the model file, so a model keeps working when these change):
    # emotion and face: "knn" or "gp" (Gaussian process).
    "emotion_model_kind": "gp",
    "face_model_kind": "gp",
    # Time context: how many earlier windows' voice features are added to each window (0 = only the window).
    "context_windows": 1,

    # Text-emotion (step 7): NRC VAD Lexicon if the data file below exists,
    # otherwise falls back to VADER automatically (see emotion/text_emotion.py) -
    # the pipeline doc lists both as acceptable. The NRC lexicon itself isn't
    # redistributable via pip/npm/GitHub in a way this project can fetch
    # automatically (its license requires requesting it from the author), so
    # this path is None by default until the practitioner downloads it
    # themselves from http://saifmohammad.com/WebPages/nrc-vad.html and points
    # here.
    "nrc_vad_lexicon_path": None,

    # Face-emotion (step 4): HSEmotion model name (see hsemotion package) and
    # how densely to sample video frames for it.
    "hsemotion_model": "enet_b0_8_best_afew",
    "face_sample_fps": 5.0,

    # Per-take opt-outs, mirrored from run_enrollment_take's skip_* args so
    # they can be set once instead of re-typed in every Record dialog.
    "skip_ser": False,
    "skip_facs": False,
    "skip_audio_features": False,
    "skip_text_emotion": False,
    "skip_face_emotion": False,
    "skip_facs_emotion": False,  # OpenFace Action Units next to the blendshapes (FACS emotion, AU view)

    # Panel ticks that are remembered between runs.
    "send_unity": False,
    "zero_rest": False,
    "send_head": False,
    "rhubarb_on": False,
    "rhubarb_strength": 0.2,
    "boost": 1.0,
    "brow_boost": 2.0,  # extra multiplier on the eyebrow blendshapes (the tracker reads brows weakly)
    # Starting emotion curve with no model: how much each guess counts. Shares are rescaled over the guesses a
    # take actually has (e.g. without OpenFace: face 0.35 and voice 0.25 -> 58% / 42%).
    "start_mix": {"face": 0.35, "facs": 0.35, "voice": 0.25},

    # 3D Face view: the last head (.glb) chosen.
    "face_model_path": "",

    # Where the face values are sent (UDP).
    "send_ip": DEFAULT_UDP_IP,
    "send_port": DEFAULT_UDP_PORT,
}


def load_settings():
    """Returns DEFAULT_SETTINGS with any saved overrides from settings.json layered on top."""
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH) as f:
                saved = json.load(f)
            settings.update({k: v for k, v in saved.items() if k in DEFAULT_SETTINGS})
        except (json.JSONDecodeError, OSError) as e:
            print(f"[warn] could not read {SETTINGS_PATH}, using defaults: {e}")
    return settings


def save_settings(settings):
    """Writes the given settings dict (only known keys) to settings.json."""
    to_save = {k: v for k, v in settings.items() if k in DEFAULT_SETTINGS}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(to_save, f, indent=2)
    print(f"Saved settings -> {SETTINGS_PATH}")


# Backwards-compatible module-level constants (still used as plain defaults
# by a couple of function signatures) - these read settings.json once at
# import time. Prefer load_settings() directly in new code so changes made
# in the Settings dialog take effect without restarting the process.
DEFAULT_WHISPER_MODEL = load_settings()["whisper_model"]
DEFAULT_OPENFACE_EXE = load_settings()["openface_exe"]
