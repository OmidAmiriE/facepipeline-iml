"""
Fixes recordings whose video is shorter/longer than their audio.

The recorder writes the video as if the camera delivered its nominal fps (30), but a webcam often
delivers fewer frames per second, so the file plays too fast and every time taken from the video
(blendshapes, AUs, face-emotion, playback) drifts away from the real-time audio. The audio is the
real-time reference, so this stretches the video's timestamps to the audio's length. It is a
lossless stream copy (no re-encoding, same frames), via ffmpeg's -itsscale.
"""

import os
import shutil
import subprocess
from pathlib import Path


def _duration(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        text=True)
    return float(out.strip())


def retime_video_to_audio(video_path, audio_path, tolerance=0.02, keep_backup=True):
    """
    Stretches video_path's timeline to match audio_path's duration. Returns
    (old_seconds, new_seconds) when it rewrote the video, or None if it was already within
    `tolerance` (fraction) or the ratio looked implausible (<0.3x or >3x - something else is
    wrong, so the file is left alone). With keep_backup the original is kept as
    <name>_original_timing.mp4. Raises if ffmpeg/ffprobe fail.
    """
    video_path, audio_path = Path(video_path), Path(audio_path)
    v, a = _duration(video_path), _duration(audio_path)
    if v <= 0 or a <= 0:
        return None
    factor = a / v
    if abs(factor - 1.0) <= tolerance or not (0.3 <= factor <= 3.0):
        return None
    fixed = video_path.with_name(video_path.stem + "_retimed_tmp" + video_path.suffix)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-itsscale", f"{factor:.6f}", "-i", str(video_path),
         "-c", "copy", str(fixed)], capture_output=True, text=True)
    if proc.returncode != 0 or not fixed.exists():
        fixed.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg retime failed: {proc.stderr.strip()[-300:]}")
    backup = video_path.with_name(video_path.stem + "_original_timing" + video_path.suffix)
    made_backup = False
    try:
        if keep_backup:
            shutil.copy2(video_path, backup)
            made_backup = True
        os.replace(fixed, video_path)  # fails on Windows if another program has the video open
    except OSError as e:
        fixed.unlink(missing_ok=True)
        if made_backup:
            backup.unlink(missing_ok=True)
        raise RuntimeError(f"could not replace {video_path.name} - is it open in the panel or another "
                           f"program? Close it (or load a different take in the panel) and run this "
                           f"again. ({e})") from e
    return v, _duration(video_path)
