"""
Audio feature extraction via openSMILE eGeMAPS (frame-level Low-Level
Descriptors - pitch, loudness, jitter/shimmer, HNR, spectral slope/formants,
energy-slope, 25 dimensions total).

Frames are averaged into sliding windows using the same window/hop
convention as the SER pass (facepipeline/emotion/speech_emotion.py's
analyze_windows) and applied identically at inference time to the voice
transcript - so this feature stream lines up on the same clock as the
voice-emotion guess and the text-emotion guess, which is what lets the
trust model and the personalized model consume them together later.
"""

from pathlib import Path

_smile = None


def _get_smile():
    """Lazily loads and caches the openSMILE feature extractor (same pattern as the SER/Whisper models)."""
    global _smile
    if _smile is None:
        import opensmile

        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
    return _smile


def extract_features(audio_path, window_seconds: float = 2.0, hop_seconds: float = 0.5):
    """
    Runs openSMILE eGeMAPS LLDs over audio_path (native ~10ms frame rate),
    then averages those frames into windows of window_seconds, stepped by
    hop_seconds.

    Returns (rows, feature_names):
      - rows: [{"start_s", "end_s", "features": {name: value, ...}}, ...]
      - feature_names: the 25 eGeMAPS LLD column names, in a fixed order
        (also the key order in each row's "features" dict)
    """
    audio_path = Path(audio_path)
    smile = _get_smile()

    df = smile.process_file(str(audio_path))
    feature_names = list(df.columns)

    starts = df.index.get_level_values("start").total_seconds().to_numpy()
    ends = df.index.get_level_values("end").total_seconds().to_numpy()
    frame_times = (starts + ends) / 2.0
    values = df.to_numpy()

    total_duration = float(ends[-1]) if len(ends) else 0.0

    rows = []
    start = 0.0
    while start < total_duration:
        end = min(start + window_seconds, total_duration)
        mask = (frame_times >= start) & (frame_times < end)
        if mask.any():
            window_mean = values[mask].mean(axis=0)
            rows.append({
                "start_s": start,
                "end_s": end,
                "features": {name: float(v) for name, v in zip(feature_names, window_mean)},
            })
        start += hop_seconds

    return rows, feature_names
