"""
Runs OpenFace's FeatureExtraction.exe over a recorded enrollment video to get
a real, per-frame Action Unit curve for the panel's FACS track - replacing
the synthetic placeholder curve the panel falls back to when no
--facs-csv is given.

Requires a local OpenFace 2.x installation (the prebuilt Windows binaries
work directly, no build step) - see config.DEFAULT_OPENFACE_EXE for how to
point at it.

Note: this is a separate, offline extraction from recorded video - distinct
from the live MediaPipe -> Unity streaming in
facepipeline/capture/live_face_stream.py, which already runs in real time
during a live session. This module exists to populate the enrollment
panel's FACS review/editing track from a completed recording.
"""

import csv
import subprocess
from pathlib import Path

from ..config import DEFAULT_OPENFACE_EXE

# The 17 action units OpenFace 2.x reports an intensity ("_r", 0-5 scale) for.
OPENFACE_AUS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU45",
]


def run_openface(video_path, out_dir, exe_path=None):
    """
    Runs FeatureExtraction.exe on video_path, writing its CSV into out_dir.
    Returns the path to that CSV.

    Raises FileNotFoundError if the exe isn't where expected, RuntimeError
    if OpenFace runs but fails.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    exe_path = Path(exe_path or DEFAULT_OPENFACE_EXE)

    if not exe_path.exists():
        raise FileNotFoundError(
            f"OpenFace's FeatureExtraction.exe not found at {exe_path}. "
            f"Set config.DEFAULT_OPENFACE_EXE, the OPENFACE_EXE env var, or pass exe_path=."
        )

    out_name = video_path.stem
    # -aus: only the Action Units (plus timestamp/success) - without it OpenFace also writes landmarks, gaze,
    # HOG features and a folder of aligned face images for every frame, which is slow and takes a lot of space
    cmd = [str(exe_path), "-f", str(video_path), "-out_dir", str(out_dir), "-of", out_name, "-aus"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    csv_path = out_dir / f"{out_name}.csv"
    if proc.returncode != 0 or not csv_path.exists():
        raise RuntimeError(f"OpenFace failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    return csv_path


def parse_openface_csv(csv_path):
    """
    Parses OpenFace's output CSV into (au_names, times, values): AU
    intensity columns (AUxx_r, 0-5 scale) normalized to 0..1 to match this
    project's FACS curve convention (see facepipeline/io.py).
    """
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        au_cols = [c for c in reader.fieldnames if c.endswith("_r") and c.replace("_r", "") in OPENFACE_AUS]
        au_names = [c.replace("_r", "") for c in au_cols]
        values = {name: [] for name in au_names}
        times = []

        for row in reader:
            # OpenFace still writes a row (with meaningless AU numbers) for frames where it found no
            # face; skip those so blank/no-face stretches become gaps instead of phantom data.
            if "success" in row and float(row["success"]) == 0:
                continue
            times.append(float(row["timestamp"]))
            for col, name in zip(au_cols, au_names):
                intensity = float(row[col])
                values[name].append(min(1.0, max(0.0, intensity / 5.0)))

    return au_names, times, values


def extract_facs_curve(video_path, out_dir="recordings", exe_path=None):
    """
    Runs OpenFace on video_path and returns (au_names, curves) in this
    project's {au: [[t, val], ...]} shape, ready for facepipeline.io.save_facs_csv.
    """
    csv_path = run_openface(video_path, out_dir, exe_path=exe_path)
    au_names, times, values = parse_openface_csv(csv_path)
    curves = {name: [[t, v] for t, v in zip(times, values[name])] for name in au_names}
    return au_names, curves
