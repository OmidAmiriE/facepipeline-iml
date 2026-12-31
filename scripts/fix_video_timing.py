"""Fix videos whose length doesn't match their audio (see facepipeline/capture/video_timing.py).

Usage: python scripts/fix_video_timing.py recordings/take_01 recordings/take_02 ...
(each argument is the take path without extension; needs <take>.mp4 and <take>.wav)

The original video is kept as <take>_original_timing.mp4. AFTER this, re-run extraction on each
take (panel: Re-run extraction), because every time stamp taken from the old video was off.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys
from pathlib import Path

from facepipeline.capture.video_timing import retime_video_to_audio

for stem in sys.argv[1:]:
    stem = Path(stem)
    try:
        res = retime_video_to_audio(stem.with_suffix(".mp4"), stem.with_suffix(".wav"))
    except Exception as e:
        print(f"{stem.name}: FAILED - {e}")
        continue
    print(f"{stem.name}: already in sync" if res is None else f"{stem.name}: video {res[0]:.2f}s -> {res[1]:.2f}s")
