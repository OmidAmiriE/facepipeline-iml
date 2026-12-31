"""
Color palette, layout constants, and small display helpers for the
enrollment panel. Moved out of enrollment_panel.py (values unchanged) so the
panel module focuses on layout/behavior rather than styling constants.
"""

# Color palette (light/white theme)
BG = "#ffffff"
PANEL = "#f4f4f6"
PANEL2 = "#e9e9ec"
LINE = "#d5d5da"
TEXT = "#1c1c1e"
TEXT_DIM = "#5a5a60"
TEXT_FAINT = "#9a9aa0"
AUDIO_C = "#6b7280"
EMOTION_C = "#ff7a00"   # final curve - the editable one, seeded from voice, hand-corrected from there
VOICE_EMO_C = "#12b24a"  # voice-emotion guess (SpeechBrain SER) - reference only, not editable
TEXT_EMO_C = "#8e3cf0"  # text-emotion guess - reference only, not editable
FACS_EMO_C = "#8d5a2b"  # FACS emotion: emotion read from OpenFace Action Units - reference only, not editable
FACE_EMO_C = "#1479ff"  # face-emotion guess - reference only, not editable
MODEL_EMO_C = "#e0189a"  # personalized-KNN emotion guess (voice + learned corrections) - reference only
FACS_C = "#1f8f7e"
EDITED_C = "#f2a900"  # a model-face point the practitioner has edited (predicted points keep MODEL_EMO_C)
PLAYHEAD_C = "#d1483a"
GUESS_DIM_C = "#d3d3d8"  # what a voice/text/face guess dot fades to while a *different* one is hovered

# Layout constants
LANE_X = 90
LANE_W = 720
TRACK_H = 46


def quad_color(v, a):
    """Returns a hex color for a valence/arousal point based on its quadrant."""
    if v >= 0 and a >= 0:
        return "#e0a340"
    if v < 0 and a >= 0:
        return "#e0714a"
    if v < 0 and a < 0:
        return "#5c7ee0"
    return "#6fbf8c"
