"""
Shared file I/O: reading/writing the CSV/JSON formats used by both the
enrollment recorder and the review panel.

Data shapes here match the real, working enrollment_panel.py exactly
(not a redesigned schema):
  - emotion keyframe: {"t", "v", "a", "label", "confidence"} (confidence is
    dropped once a keyframe has been hand-corrected - see panel/enrollment_panel.py)
  - FACS/blendshape curves: {au_name: [[t, val], [t, val], ...]} - a plain
    mutable list-of-[t, val] per AU, since the panel drags/rewrites values
    in place.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .emotion.speech_emotion import VA_MAP


# ---------------------------------------------------------------------------
# Emotion curve CSV (start_s, end_s, label, confidence) - written after
# analyze_windows(), read back into editable keyframes by the panel.
# ---------------------------------------------------------------------------

def save_emotion_curve_csv(path: Path, rows):
    """rows: iterable of dicts with start_s, end_s, label, confidence."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "label", "confidence"])
        for row in rows:
            writer.writerow([
                f"{row['start_s']:.2f}",
                f"{row['end_s']:.2f}",
                row["label"],
                f"{row['confidence']:.3f}",
            ])
    print(f"Saved curve -> {path}")


def print_emotion_curve(rows):
    print(f"\n--- Automatic emotion mapping ({len(rows)} windows) ---")
    for row in rows:
        print(f"{row['start_s']:5.1f}s - {row['end_s']:5.1f}s  {row['label']:10s}  conf={row['confidence']:.2f}")


def load_emotion_csv(path):
    """
    Reads a *_emotion_curve.csv (from analyze_windows/save_emotion_curve_csv)
    into editable keyframes: {"t", "v", "a", "label", "confidence"}, seeded
    from VA_MAP (the single source of truth for label -> VA position).
    """
    keyframes = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            start, end = float(row["start_s"]), float(row["end_s"])
            label = row["label"].strip().lower()
            conf = float(row["confidence"])
            v, a = VA_MAP.get(label, (0.0, 0.0))
            keyframes.append({
                "t": (start + end) / 2, "v": v, "a": a,
                "label": label, "confidence": conf,
            })
    return keyframes


# ---------------------------------------------------------------------------
# FACS / blendshape curve CSV - generic "time,AU1,AU4,AU12,..." format.
# ---------------------------------------------------------------------------

def load_facs_csv(path):
    """Generic 'time,AU1,AU4,AU12,...' CSV. Returns (au_names, {au: [[t, val], ...]})."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        au_names = [c for c in reader.fieldnames if c.lower() != "time"]
        curves = {au: [] for au in au_names}
        for row in reader:
            t = float(row["time"])
            for au in au_names:
                curves[au].append([t, float(row[au])])
    return au_names, curves


def save_facs_csv(path, au_names, facs_curves):
    """Writes edited FACS curves back out in the same 'time,AU1,AU4,...' format."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time"] + list(au_names))
        n_rows = len(next(iter(facs_curves.values())))
        for i in range(n_rows):
            t = facs_curves[au_names[0]][i][0]
            row = [t] + [facs_curves[au][i][1] for au in au_names]
            writer.writerow(row)
    print(f"Saved -> {path}")


# ---------------------------------------------------------------------------
# Generic valence/arousal curve CSV - shared by the text-emotion and
# face-emotion passes (facepipeline/emotion/text_emotion.py,
# facepipeline/emotion/face_emotion.py), both of which already produce a
# continuous (v, a) per window rather than a SpeechBrain-style label needing
# a VA_MAP lookup. Loads into the same keyframe shape as load_emotion_csv
# ({"t","v","a","label","confidence"}) so the panel can treat all emotion
# curves (voice/text/face/blended) uniformly.
# ---------------------------------------------------------------------------

def save_va_curve_csv(path, rows):
    """rows: iterable of dicts with start_s, end_s, v, a, and optionally label, confidence."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "v", "a", "label", "confidence"])
        for row in rows:
            writer.writerow([
                f"{row['start_s']:.2f}", f"{row['end_s']:.2f}",
                f"{row['v']:.4f}", f"{row['a']:.4f}",
                row.get("label", ""), f"{row.get('confidence', 1.0):.3f}",
            ])
    print(f"Saved VA curve -> {path}")


def load_va_curve_csv(path):
    """
    Reads a save_va_curve_csv() file into editable keyframes:
    {"t","v","a","label","confidence","start_s","end_s"}. "t" (the midpoint)
    is what most consumers use for x-position/nearest-neighbor lookups, same
    as before; start_s/end_s are carried through too (not just collapsed into
    "t") so a consumer that cares about a row's actual span - e.g. the panel
    drawing a "how long is this guess active for" bar for text_emotion's
    per-word rows - doesn't have to re-derive it.
    """
    keyframes = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            start, end = float(row["start_s"]), float(row["end_s"])
            keyframes.append({
                "t": (start + end) / 2,
                "v": float(row["v"]), "a": float(row["a"]),
                "label": row.get("label") or "",
                "confidence": float(row["confidence"]) if row.get("confidence") else 1.0,
                "start_s": start, "end_s": end,
            })
    return keyframes


# ---------------------------------------------------------------------------
# Audio feature CSV (openSMILE eGeMAPS LLDs, averaged per window) - one row
# per window, "start_s,end_s,<feature name>,..." with a fixed feature-name
# order carried in the header so later stages (trust model, personalized
# model) can load this without caring what order dict keys came out in.
# ---------------------------------------------------------------------------

def save_audio_features_csv(path, rows, feature_names):
    """rows: iterable of {"start_s", "end_s", "features": {name: value, ...}}."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s"] + list(feature_names))
        for row in rows:
            feats = row["features"]
            writer.writerow([
                f"{row['start_s']:.3f}", f"{row['end_s']:.3f}",
            ] + [feats[name] for name in feature_names])
    print(f"Saved audio features -> {path}")


def load_audio_features_csv(path):
    """Returns (feature_names, rows) where rows are {"start_s","end_s","features"}."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        feature_names = [c for c in reader.fieldnames if c not in ("start_s", "end_s")]
        rows = []
        for row in reader:
            rows.append({
                "start_s": float(row["start_s"]),
                "end_s": float(row["end_s"]),
                "features": {name: float(row[name]) for name in feature_names},
            })
    return feature_names, rows


# ---------------------------------------------------------------------------
# Emotion keyframes JSON (the panel's edited output).
# ---------------------------------------------------------------------------

def save_keyframes_json(path, keyframes):
    path = Path(path)
    with open(path, "w") as f:
        json.dump(keyframes, f, indent=2)
    print(f"Saved -> {path}")


def load_keyframes_json(path):
    """Reads back a save_keyframes_json() file - hand-corrected keyframes, already
    in the panel's own {"t","v","a","label","confidence"} shape, no reparsing needed."""
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# .faceanim project manifest - one per enrollment take, sitting alongside its
# other files. Points at every raw per-take output (written once by
# run_enrollment_take) and, once the practitioner has corrected anything in
# the panel, an "edits" section pointing at the hand-corrected versions -
# added by enrollment_panel.py's save_edits(), never by run_enrollment_take.
# This is what the panel's "Open project..." browse button reads, replacing
# a fixed set of --video/--audio/--emotion-csv/... CLI flags with a single
# file that already knows about every sibling file for that take (and any
# saved corrections), so opening a take doesn't silently lose edits saved
# from a previous session.
#
# Paths are stored as bare filenames (not absolute, not cwd-relative) and
# resolved back to a real path next to the manifest on load - every file for
# one take already lives together in the same out_dir, so this keeps the
# whole folder portable if it's ever moved or renamed.
# ---------------------------------------------------------------------------

_PROJECT_FIELDS = ("video", "audio", "emotion_csv", "facs_csv", "audio_features_csv",
                   "text_emotion_csv", "face_emotion_csv", "transcript_json", "blendshapes_csv")


def _basename_or_none(p):
    return Path(p).name if p else None


def save_project_file(path, video=None, audio=None, emotion_csv=None, facs_csv=None,
                       audio_features_csv=None, text_emotion_csv=None, face_emotion_csv=None,
                       transcript_json=None, edits=None, blendshapes_csv=None):
    """
    Writes/overwrites a .faceanim manifest. `edits` (optional): a dict like
    {"emotion_keyframes_json": path, "facs_edited_csv": path,
    "transcript_edited_json": path} - only the keys actually saved need be
    present, missing/None entries just mean that part hasn't been hand-edited
    yet. Returns the manifest dict actually written (paths as stored, i.e.
    bare filenames - use load_project_file to read one back resolved).
    """
    path = Path(path)
    # Re-running extraction rewrites the manifest; keep any previously saved corrections (whose
    # files still exist) unless this call supplies a newer file for the same key.
    merged_edits = {}
    if path.exists():
        try:
            with open(path) as f:
                old = json.load(f).get("edits") or {}
            merged_edits = {k: v for k, v in old.items() if v and (path.parent / v).exists()}
        except (OSError, ValueError):
            merged_edits = {}
    merged_edits.update({k: _basename_or_none(v) for k, v in (edits or {}).items() if v})
    values = dict(video=video, audio=audio, emotion_csv=emotion_csv, facs_csv=facs_csv,
                  audio_features_csv=audio_features_csv, text_emotion_csv=text_emotion_csv,
                  face_emotion_csv=face_emotion_csv, transcript_json=transcript_json,
                  blendshapes_csv=blendshapes_csv)
    manifest = {
        "version": 1,
        "name": path.stem,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        **{k: _basename_or_none(values[k]) for k in _PROJECT_FIELDS},
        "edits": merged_edits,
    }
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved project -> {path}")
    return manifest


def load_project_file(path):
    """
    Reads a .faceanim manifest, resolving every stored filename back to a
    real path next to the manifest file. Returns the manifest dict with all
    path fields resolved to strings (None stays None).
    """
    path = Path(path)
    with open(path) as f:
        manifest = json.load(f)
    base = path.parent

    def resolve(name):
        return str(base / name) if name else None

    for key in _PROJECT_FIELDS:
        manifest[key] = resolve(manifest.get(key))
    manifest["edits"] = {k: resolve(v) for k, v in (manifest.get("edits") or {}).items()}
    return manifest


# ---------------------------------------------------------------------------
# Transcript JSON (Whisper output) - practitioner-editable text + timestamps.
# ---------------------------------------------------------------------------

def save_transcript_json(path, transcript):
    """transcript: {"text", "words": [{"word","start","end"}], "segments": [...]}."""
    path = Path(path)
    with open(path, "w") as f:
        json.dump(transcript, f, indent=2)
    print(f"Saved transcript -> {path}")


def load_transcript_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Waveform display helper (used by the panel to draw the audio track).
# ---------------------------------------------------------------------------

def compute_waveform_bins(samples, sr, n_bins):
    """RMS energy per bin, peak-normalized to 0..1, for drawing the audio track."""
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    n = len(samples)
    bin_size = max(1, n // n_bins)
    bins = []
    for i in range(n_bins):
        chunk = samples[i * bin_size:(i + 1) * bin_size]
        bins.append(float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0)
    peak = max(bins) or 1.0
    return [b / peak for b in bins]
