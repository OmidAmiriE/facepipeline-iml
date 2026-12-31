"""
Speech-emotion-recognition (SER) via SpeechBrain's IEMOCAP wav2vec2 model.

This module is the single source of truth for:
  - VA_MAP: how SpeechBrain's 4 categorical labels seed a valence/arousal
    position (previously duplicated between record_enrollment.py and
    enrollment_panel.py - now both import it from here).
  - analyze_windows(): the sliding-window classification pass over a wav
    file (previously "auto_map_emotion" in record_enrollment.py). It now
    returns structured data instead of writing a CSV directly, so future
    pipeline stages (e.g. feeding the trust model) can call it without
    going through disk.

The classifier checkpoint is loaded lazily and cached at module level, so
repeated calls (e.g. across many enrollment takes, or from future
inference-time code) don't reload the model from scratch every time.
"""

import os
from pathlib import Path

import soundfile as sf

from ..config import SAMPLE_RATE, SPEECHBRAIN_SER_SOURCE

# Rough seed positions on the valence/arousal circumplex for each SpeechBrain
# IEMOCAP label. These are starting points only - the practitioner corrects
# them by hand in the enrollment panel. (Values unchanged from the original
# enrollment_panel.py, which is where this table used to live.)
VA_MAP = {
    "neu": (0.0, -0.05), "neutral": (0.0, -0.05),
    "hap": (0.55, 0.5), "happy": (0.55, 0.5),
    "ang": (-0.5, 0.55), "angry": (-0.5, 0.55),
    "sad": (-0.45, -0.45),
}

_classifier = None


def _get_classifier():
    """Lazily loads and caches the SpeechBrain SER classifier."""
    global _classifier
    if _classifier is None:
        from speechbrain.inference.interfaces import foreign_class
        from speechbrain.utils.fetching import LocalStrategy

        # COPY, not SpeechBrain's default SYMLINK: on Windows a symbolic link needs administrator rights or
        # Developer Mode, so on an ordinary PC the default fails while setting up the downloaded model.
        _classifier = foreign_class(
            source=SPEECHBRAIN_SER_SOURCE,
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
            local_strategy=LocalStrategy.COPY,
        )
    return _classifier


def analyze_windows(audio_path: Path, window_seconds: float = 2.0, hop_seconds: float = 0.5,
                    context_seconds: float = None):
    """
    Runs the SER classifier over sliding windows of the recorded audio.

    context_seconds: how much sound the classifier hears for each window - that many seconds centred on the
    window (clipped at the ends of the take). None = the "ser_context_seconds" setting. A row's start_s/end_s
    stay the window's own, so the guesses line up with every other per-window pass.

    Returns a list of dicts: {"start_s", "end_s", "label", "confidence"}.
    This is the "automatic mapping" - a first-pass proposal the practitioner
    then hand-adjusts in the editable emotion pane, rather than tagging from
    a blank timeline.
    """
    audio_path = Path(audio_path)
    classifier = _get_classifier()

    audio, sr = sf.read(str(audio_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # collapse to mono if needed
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE}Hz audio, got {sr}Hz. Re-record or resample first.")

    if context_seconds is None:
        from ..config import load_settings
        context_seconds = float(load_settings().get("ser_context_seconds") or window_seconds)
    window_n = int(window_seconds * SAMPLE_RATE)
    hop_n = int(hop_seconds * SAMPLE_RATE)
    context_n = max(window_n, int(context_seconds * SAMPLE_RATE))

    return _classify_windows(classifier, audio, window_n, hop_n, context_n)


def _classify_windows(classifier, audio, window_n, hop_n, context_n=None):
    """
    Classifies each window by passing the samples straight to the model as a tensor
    (classify_batch) - no scratch file. The old route wrote each window to a file and called
    classify_file(), which breaks on Windows: SpeechBrain mangles absolute paths such as
    C:\\Users\\... (drive-letter backslash dropped), and a fixed shared file name also broke when
    two extractions overlapped. If classify_batch is unavailable on this model, falls back to the
    file route using a relative, per-process file name.
    """
    import numpy as np
    import torch

    rows = []
    start = 0
    use_file = False
    fallback = Path(f"_window_tmp_{os.getpid()}.wav")
    try:
        while start < len(audio):
            end = min(start + window_n, len(audio))
            if (end - start) < window_n * 0.5:  # skip too-short trailing window
                break
            if context_n and context_n > window_n:  # hear more: context_n samples centred on the window
                mid = (start + end) // 2
                c0 = max(0, mid - context_n // 2)
                c1 = min(len(audio), c0 + context_n)
                c0 = max(0, c1 - context_n)
                chunk = audio[c0:c1]
            else:
                chunk = audio[start:end]
            if not use_file:
                try:
                    batch = torch.from_numpy(np.asarray(chunk, dtype=np.float32)).unsqueeze(0)
                    out_prob, score, index, label = classifier.classify_batch(batch)
                except AttributeError:
                    use_file = True
            if use_file:
                sf.write(str(fallback), chunk, SAMPLE_RATE)
                out_prob, score, index, label = classifier.classify_file(str(fallback))
            rows.append({
                "start_s": start / SAMPLE_RATE,
                "end_s": end / SAMPLE_RATE,
                "label": label[0],
                "confidence": float(score),
            })
            start += hop_n
    finally:
        fallback.unlink(missing_ok=True)
    return rows
