"""
Rhubarb Lip Sync integration: audio (+ optional transcript) -> mouth-shape cues -> ARKit blendshape values.

Rhubarb is a separate command-line program (download the release for your OS from
github.com/DanielSWolf/rhubarb-lip-sync/releases and set its path in Settings). It writes
"mouth cues": time spans, each labelled with one of the shapes A-H or X. This module runs it,
turns those labels into values for the mouth blendshapes, and mixes them into the face values.
Rhubarb is a separate layer: it never changes the stored face values, only what is played/sent.
"""

import json
import os
import subprocess
import tempfile

# Each Rhubarb shape -> ARKit blendshape values (0..1). Starting guesses; tune by eye in Unity.
MOUTH_TO_ARKIT = {
    "A": {"mouthPressLeft": 0.5, "mouthPressRight": 0.5, "mouthClose": 0.3},                       # P/B/M
    "B": {"jawOpen": 0.12, "mouthStretchLeft": 0.4, "mouthStretchRight": 0.4},                      # clenched teeth
    "C": {"jawOpen": 0.45, "mouthLowerDownLeft": 0.3, "mouthLowerDownRight": 0.3,
          "mouthUpperUpLeft": 0.15, "mouthUpperUpRight": 0.15},                                     # EH/AE
    "D": {"jawOpen": 0.8, "mouthLowerDownLeft": 0.4, "mouthLowerDownRight": 0.4,
          "mouthUpperUpLeft": 0.2, "mouthUpperUpRight": 0.2},                                       # AA
    "E": {"jawOpen": 0.35, "mouthFunnel": 0.5, "mouthPucker": 0.2},                                 # AO/ER
    "F": {"jawOpen": 0.15, "mouthPucker": 0.8, "mouthFunnel": 0.3},                                 # UW/OW/W
    "G": {"jawOpen": 0.15, "mouthRollLower": 0.5, "mouthUpperUpLeft": 0.25, "mouthUpperUpRight": 0.25},  # F/V
    "H": {"jawOpen": 0.4, "mouthLowerDownLeft": 0.2, "mouthLowerDownRight": 0.2},                   # long L
    "X": {},                                                                                        # rest
}

MOUTH_NAMES = sorted({n for shape in MOUTH_TO_ARKIT.values() for n in shape})
DEFAULT_STRENGTH = 0.20
FADE = 0.04  # seconds of cross-fade between neighbouring shapes


def run_rhubarb(audio_path, exe, out_json, dialog_text=None):
    """Runs Rhubarb on a wav file and writes out_json. Returns the list of cues. Raises RuntimeError."""
    if not exe or not os.path.exists(exe):
        raise RuntimeError("Rhubarb executable not found - set its path in Settings (Rhubarb).")
    cmd = [exe, "-f", "json", "-o", str(out_json), "-q", "--machineReadable"]
    dialog_file = None
    try:
        if dialog_text and dialog_text.strip():
            fd, dialog_file = tempfile.mkstemp(suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(dialog_text.strip())
            cmd += ["-d", dialog_file]
        cmd.append(str(audio_path))
        proc = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        if dialog_file and os.path.exists(dialog_file):
            os.remove(dialog_file)
    if proc.returncode != 0 or not os.path.exists(out_json):
        raise RuntimeError(f"Rhubarb failed: {(proc.stderr or proc.stdout).strip()[-400:]}")
    return load_cues(out_json)


def load_cues(path):
    with open(path, encoding="utf-8") as f:
        return [{"start": float(c["start"]), "end": float(c["end"]), "value": c["value"]}
                for c in json.load(f).get("mouthCues", [])]


def _shape_at(cues, t):
    for c in cues:
        if c["start"] <= t < c["end"]:
            return c["value"]
    return "X"


def mouth_at(cues, t):
    """ARKit mouth values at time t, cross-fading over FADE seconds around each cue boundary."""
    if not cues:
        return {}
    cur = _shape_at(cues, t)
    out = dict(MOUTH_TO_ARKIT.get(cur, {}))
    for c in cues:  # blend with the neighbour whose boundary is within FADE/2
        if c["start"] <= t < c["end"]:
            if t - c["start"] < FADE / 2:
                other, w = _shape_at(cues, c["start"] - 1e-4), 0.5 - (t - c["start"]) / FADE
            elif c["end"] - t < FADE / 2:
                other, w = _shape_at(cues, c["end"] + 1e-4), 0.5 - (c["end"] - t) / FADE
            else:
                break
            a, b = MOUTH_TO_ARKIT.get(cur, {}), MOUTH_TO_ARKIT.get(other, {})
            out = {n: a.get(n, 0.0) * (1 - w) + b.get(n, 0.0) * w for n in set(a) | set(b)}
            break
    return out


def strength_at(keyframes, t, default=DEFAULT_STRENGTH):
    """Rhubarb strength (0..1) at time t: linear between the keyframes' "rhubarb" values, held at the ends."""
    if not keyframes:
        return default
    pts = [(k["t"], k.get("rhubarb", default)) for k in keyframes]
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
        if t <= t1:
            return s0 + (s1 - s0) * ((t - t0) / (t1 - t0) if t1 > t0 else 0.0)
    return pts[-1][1]


def mix(face_values, cues, strength, t):
    """(1-s)*face + s*rhubarb on the mouth blendshapes only (ARKit names). Other values pass through."""
    if not cues or strength <= 0 or face_values is None:
        return face_values
    rh = mouth_at(cues, t)
    out = dict(face_values)
    for n in MOUTH_NAMES:
        out[n] = (1 - strength) * out.get(n, 0.0) + strength * rh.get(n, 0.0)
    return out
