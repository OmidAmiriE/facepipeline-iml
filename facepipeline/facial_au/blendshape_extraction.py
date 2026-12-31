"""
Offline MediaPipe blendshape extraction: runs the Face Landmarker (the same
.task model live_face_stream.py uses) over an already-recorded video and
returns the 52 ARKit-style blendshape scores per frame.

This is the "face target" for the personalized model when Settings ->
"Face target" is "blendshapes" (the default). It deliberately returns the
same shape as extract_facs_curve() ({name: [[t, val], ...]}) so it can be
saved with io.save_facs_csv and drawn/edited by the panel like AU curves.

The "_neutral" entry MediaPipe emits is dropped, matching the UDP packets
live_face_stream.py sends to Unity. Head pose is appended as three extra curves (HeadPitch/Yaw/Roll, 0..1, 0.5 = the take's typical pose).
"""

from pathlib import Path

import math

import cv2
import numpy as np

from ..config import DEFAULT_MEDIAPIPE_MODEL_PATH, HEAD_NAMES, HEAD_RANGE_DEG


def _euler_degrees(m):
    """(pitch, yaw, roll) in degrees from MediaPipe's 4x4 face transformation matrix."""
    sy = math.sqrt(m[0][0] ** 2 + m[1][0] ** 2)
    if sy >= 1e-6:
        x, y, z = math.atan2(m[2][1], m[2][2]), math.atan2(-m[2][0], sy), math.atan2(m[1][0], m[0][0])
    else:
        x, y, z = math.atan2(-m[1][2], m[1][1]), math.atan2(-m[2][0], sy), 0.0
    return math.degrees(x), math.degrees(y), math.degrees(z)


def _head_curves(times, angles):
    """angles: one (pitch, yaw, roll) or None per frame -> {HeadPitch: [[t, v], ...], ...} as 0..1 values,
    0.5 = this take's median pose (so where the camera happened to sit does not matter)."""
    arr = np.array([a if a is not None else (np.nan,) * 3 for a in angles], dtype=float)
    out = {}
    for j, name in enumerate(HEAD_NAMES):
        col = arr[:, j]
        ok = np.isfinite(col)
        r = np.radians(col[ok])  # circular mean, so a pose near +-180 degrees does not average to 0
        med = float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))) if ok.any() else 0.0
        d = (np.nan_to_num(col, nan=med) - med + 180.0) % 360.0 - 180.0   # wrap-safe difference
        v = np.clip(0.5 + d / (2 * HEAD_RANGE_DEG), 0.0, 1.0)
        out[name] = [[float(t), float(x)] for t, x in zip(times, v)]
    return out


def extract_blendshape_curves(video_path, model_path=DEFAULT_MEDIAPIPE_MODEL_PATH, on_progress=None):
    """
    Returns (names, curves): names is the ordered list of blendshape names,
    curves is {name: [[t_seconds, score], ...]}. Frames where no face is
    detected are skipped (so curves can have gaps; consumers should
    interpolate). Raises FileNotFoundError if the model file is missing.
    """
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not Path(model_path).exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    names, curves = None, {}
    head_t, head_a = [], []
    idx, last_ms = 0, -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            # Timestamps must be strictly increasing for VIDEO mode.
            ts_ms = max(int(t * 1000), last_ms + 1)
            last_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            if result.face_blendshapes:
                shapes = [s for s in result.face_blendshapes[0] if s.category_name != "_neutral"]
                if names is None:
                    names = [s.category_name for s in shapes]
                    curves = {n: [] for n in names}
                for s in shapes:
                    curves[s.category_name].append([t, float(s.score)])
                mats = getattr(result, "facial_transformation_matrixes", None)
                head_t.append(t)
                head_a.append(_euler_degrees(mats[0]) if mats is not None and len(mats) else None)
            idx += 1
            if on_progress and total and idx % 60 == 0:
                on_progress(idx / total)
    finally:
        cap.release()
        detector.close()

    if not names:
        raise RuntimeError("no face detected in any frame")
    curves.update(_head_curves(head_t, head_a))
    return names + list(HEAD_NAMES), curves


def first_frame_blendshapes(video_path, model_path=DEFAULT_MEDIAPIPE_MODEL_PATH, max_frames=15):
    """The 51 blendshape scores ({name: score}, no "_neutral") of the video's first frame - the person's
    resting expression. If no face is found in frame 0, the next frames are tried (up to max_frames).
    Raises RuntimeError if none has a face, FileNotFoundError if the MediaPipe model is missing."""
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not Path(model_path).exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"could not open video: {video_path}")
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if result.face_blendshapes:
                return {c.category_name: float(c.score) for c in result.face_blendshapes[0]
                        if c.category_name != "_neutral"}
    finally:
        cap.release()
        detector.close()
    raise RuntimeError("no face found in the first frames of the video")
