"""
Independent face-emotion reading (pipeline step 4): HSEmotion run on the
enrollment video, giving a third emotion marker on the circumplex pad
alongside voice and text - enrollment only, since no camera exists at
inference.

Uses OpenCV's bundled Haar cascade for face detection (already shipped with
opencv-python, no extra model file to fetch) rather than pulling in another
tracker just for this - MediaPipe's FaceLandmarker or OpenFace's own face
detection are natural swap-ins later if Haar's accuracy on the enrollment
footage turns out to be the weak link.

NOTE: this has not been run end-to-end against a real enrollment take in
this environment - hsemotion's exact input convention (crop size, RGB vs
BGR) is implemented per its published usage but should be sanity-checked
against a real frame before the output is trusted, not assumed correct
just because it runs without error. Per the caution about the pipeline
doc's "Working" annotations, this is NOT marked working until that happens.
"""

from pathlib import Path

import cv2

# HSEmotion's 8-class (AffectNet-style) output, mapped to rough circumplex
# seed positions - same role as speech_emotion.VA_MAP: approximate
# literature-based placements (Russell-style circumplex), not measured from
# this project's own data. The practitioner corrects them by hand like every
# other automatic guess here.
FACE_VA_MAP = {
    "anger": (-0.51, 0.59),
    "contempt": (-0.42, 0.11),
    "disgust": (-0.60, 0.35),
    "fear": (-0.64, 0.60),
    "happiness": (0.81, 0.51),
    "neutral": (0.0, 0.0),
    "sadness": (-0.63, -0.27),
    "surprise": (0.4, 0.67),
}

_detector = None
_hsemotion = None
_hsemotion_model_name = None


def _get_detector():
    global _detector
    if _detector is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _detector = cv2.CascadeClassifier(cascade_path)
    return _detector


def _get_hsemotion(model_name):
    """
    Lazily loads and caches the HSEmotion recognizer (reloads if the model
    name changes).

    HSEmotion's own checkpoint loader calls torch.load() on a fully pickled
    model object (not just a state_dict) that it downloads itself from its
    GitHub repo on first use. PyTorch 2.6 changed torch.load's default to
    weights_only=True, which refuses to unpickle arbitrary classes (here,
    timm's EfficientNet) unless explicitly allowlisted - so this fails on
    any torch>=2.6 install with a "Weights only load failed" error, not
    because anything is actually wrong with the download. HSEmotion's own
    code doesn't pass weights_only=False, so we patch torch.load to default
    to it for the moment it takes HSEmotionRecognizer to load - scoped
    narrowly (restored right after) rather than weakening torch.load for
    the whole process. This trusts the specific .pt file HSEmotion fetches
    from its own repo; it does not affect any other model this project loads.
    """
    global _hsemotion, _hsemotion_model_name
    if _hsemotion is None or _hsemotion_model_name != model_name:
        import torch

        from hsemotion.facial_emotions import HSEmotionRecognizer

        device = "cuda" if torch.cuda.is_available() else "cpu"

        _original_load = torch.load

        def _weights_only_false_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _original_load(*args, **kwargs)

        torch.load = _weights_only_false_load
        try:
            _hsemotion = HSEmotionRecognizer(model_name=model_name, device=device)
        finally:
            torch.load = _original_load
        _hsemotion_model_name = model_name
    return _hsemotion


def _largest_face(gray, detector):
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])  # widest*tallest box


def analyze_windows(video_path, window_seconds: float = 2.0, hop_seconds: float = 0.5,
                     sample_fps: float = 5.0, model_name: str = "enet_b0_8_best_afew"):
    """
    Samples frames at sample_fps, runs face detection + HSEmotion on each,
    and averages the resulting valence/arousal per window (same sliding
    window/hop convention as the other per-window passes, so this lines up
    in time with the voice- and text-emotion curves).

    Returns a list of dicts: {"start_s", "end_s", "v", "a", "label", "confidence"}.
    confidence is the mean HSEmotion class-probability of frames in that
    window where a face was actually detected; frames with no detected face
    are skipped entirely rather than counted as a confident "neutral".
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0.0
    if duration <= 0:
        cap.release()
        return []

    detector = _get_detector()
    hsemotion = _get_hsemotion(model_name)

    sample_step = max(1, int(round(fps / sample_fps)))
    samples = {}  # t_seconds -> (v, a, label, prob)
    idx = 0
    while True:
        if idx % sample_step:  # a frame that is not sampled: step over it without converting it
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if True:
            t = idx / fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            box = _largest_face(gray, detector)
            if box is not None:
                x, y, w, h = box
                crop = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
                label, scores = hsemotion.predict_emotions(crop, logits=False)
                v, a = FACE_VA_MAP.get(label.strip().lower(), (0.0, 0.0))
                samples[t] = (v, a, label, float(max(scores)))
        idx += 1
    cap.release()

    rows = []
    start = 0.0
    while start < duration:
        end = min(start + window_seconds, duration)
        hits = [s for t, s in samples.items() if start <= t < end]
        if hits:
            v = sum(h[0] for h in hits) / len(hits)
            a = sum(h[1] for h in hits) / len(hits)
            conf = sum(h[3] for h in hits) / len(hits)
            label = max(set(h[2] for h in hits), key=lambda lab: sum(1 for h in hits if h[2] == lab))
            rows.append({"start_s": start, "end_s": end, "v": v, "a": a, "label": label, "confidence": conf})
        start += hop_seconds

    return rows
