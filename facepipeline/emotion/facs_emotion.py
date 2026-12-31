"""
FACS emotion: an emotion guess read from facial Action Units (OpenFace), by the classic EMFACS-style
prototypes - the combinations of AUs that make up each basic emotion (Friesen & Ekman, 1983; the
simplified sets used e.g. for the Cohn-Kanade+ labels, Lucey et al., 2010).

Unlike the HSEmotion face guess (a neural network looking at the whole face), this guess explains itself:
each window's emotion comes from named muscle actions ("sad: AU1 + AU4 + AU15").

How a window is scored
  - the person's resting face is taken out first: each AU's quietest level over the take (its 10th
    percentile, RESTING_PCT) is subtracted, so a face that always has slightly raised or knitted brows doesn't
    read as constantly sad (the same idea as the panel's "Zero resting face")
  - each AU's intensity (OpenFace 0-5, stored here as 0..1) is turned into a 0..1 "how present" value that
    is full at intensity 2.5 (FACS "C", a marked action) - OpenFace intensities are usually small
  - each emotion's score is the geometric mean presence of its prototype AUs, so all of them have to be there
    together (three of fear's six AUs a little active is not fear)
  - valence/arousal is the score-weighted average of the emotions' (v, a) places, pulled toward neutral when
    every score is low (NEUTRAL_PULL), so a still face reads as neutral
Speech moves the jaw and lips all the time, so the AUs that talking makes (AU25 lips part, AU26 jaw drop)
are left out of the prototypes; otherwise every spoken word would look a little surprised or afraid.
OpenFace doesn't measure AU16 (lower lip depressor), so disgust uses AU9 + AU10 + AU15.
"""

import numpy as np

from .face_emotion import FACE_VA_MAP

PROTOTYPES = {
    "happiness": ["AU06", "AU12"],
    "sadness": ["AU01", "AU04", "AU15"],
    "surprise": ["AU01", "AU02", "AU05"],
    "fear": ["AU01", "AU02", "AU04", "AU05", "AU07", "AU20"],
    "anger": ["AU04", "AU05", "AU07", "AU23"],
    "disgust": ["AU09", "AU10", "AU15"],
}
AU_NAMES = {"AU01": "inner brow raise", "AU02": "outer brow raise", "AU04": "brow lower", "AU05": "upper lid raise",
            "AU06": "cheek raise", "AU07": "lid tighten", "AU09": "nose wrinkle", "AU10": "upper lip raise",
            "AU12": "lip corner pull", "AU14": "dimple", "AU15": "lip corner down", "AU17": "chin raise",
            "AU20": "lip stretch", "AU23": "lip tighten", "AU25": "lips part", "AU26": "jaw drop", "AU45": "blink"}
FULL_AT = 2.5 / 5.0       # stored intensity (0..1 = OpenFace 0..5) at which an AU counts as fully present
NEUTRAL_PULL = 0.6        # how strongly weak expressions are pulled toward neutral
RESTING_PCT = 10          # percentile of each AU over the take used as that person's resting level


def is_au_names(names):
    return bool(names) and all(str(n).upper().startswith("AU") for n in names)


def score_frame(values):
    """{AU: stored 0..1 intensity} -> {emotion: 0..1 score}"""
    pres = {au: min(1.0, max(0.0, float(v) / FULL_AT)) for au, v in values.items()}
    out = {}
    for emo, aus in PROTOTYPES.items():
        have = [pres[a] for a in aus if a in pres]
        if len(have) == len(aus):
            out[emo] = float(np.exp(np.mean(np.log(np.asarray(have) + 1e-3))))  # geometric mean
    return out


def va_from_scores(scores):
    """{emotion: score} -> (v, a, label, confidence)"""
    if not scores:
        return 0.0, 0.0, "neutral", 0.0
    total = sum(scores.values())
    v = sum(s * FACE_VA_MAP[e][0] for e, s in scores.items()) / (total + NEUTRAL_PULL)
    a = sum(s * FACE_VA_MAP[e][1] for e, s in scores.items()) / (total + NEUTRAL_PULL)
    best = max(scores, key=scores.get)
    label = best if scores[best] >= 0.2 else "neutral"
    return float(v), float(a), label, float(scores[best])


def analyze_curves(au_names, curves, window_seconds=0.5, hop_seconds=0.25):
    """AU curves ({au: [[t, value 0..1], ...]}, as in <take>_facs.csv) -> rows on the usual window grid:
    [{"start_s", "end_s", "v", "a", "label", "confidence"}]. Windows with no tracked frames are skipped."""
    names = [n for n in au_names if n in curves and curves[n]]
    if not names:
        return []
    t = np.array([p[0] for p in curves[names[0]]], float)
    vals = np.array([[p[1] for p in curves[n]] for n in names], float).T  # frames x AUs
    if not len(t):
        return []
    vals = np.clip(vals - np.percentile(vals, RESTING_PCT, axis=0), 0.0, None)  # take out the resting face
    rows, start, duration = [], 0.0, float(t[-1])
    while start < duration:
        end = start + window_seconds
        m = (t >= start) & (t < end)
        if m.any():
            mean = dict(zip(names, vals[m].mean(axis=0)))
            v, a, label, conf = va_from_scores(score_frame(mean))
            rows.append({"start_s": start, "end_s": min(end, duration), "v": v, "a": a, "label": label,
                         "confidence": conf})
        start += hop_seconds
    return rows


def explain(values):
    """{AU: stored intensity} -> a short text like "sadness 0.42 (AU01 0.6, AU04 0.5, AU15 0.2)" for the
    strongest emotion, for showing where the guess comes from."""
    scores = score_frame(values)
    if not scores:
        return ""
    best = max(scores, key=scores.get)
    parts = ", ".join(f"{au} {min(1.0, values.get(au, 0.0) / FULL_AT):.1f}" for au in PROTOTYPES[best])
    return f"{best} {scores[best]:.2f} ({parts})"


# Blendshapes -> AU estimates, to compare a face given as ARKit blendshapes (a model's prediction or MediaPipe's
# tracking) with OpenFace's AUs. The mean of the blendshapes that make up each AU (see unity_sender.AU_TO_ARKIT).
def blendshapes_to_aus(names, values):
    """names: blendshape names; values: (n, len(names)) array -> (au_names, (n, len(au_names)) array)"""
    from ..capture.unity_sender import AU_TO_ARKIT
    idx = {n: i for i, n in enumerate(names)}
    au_names, cols = [], []
    for au, shapes in AU_TO_ARKIT.items():
        have = [idx[s] for s in shapes if s in idx]
        if have:
            au_names.append(au)
            cols.append(np.asarray(values)[:, have].mean(axis=1))
    return au_names, (np.column_stack(cols) if cols else np.zeros((len(values), 0)))
