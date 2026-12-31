"""Run the offline MediaPipe blendshape pass on existing takes.

Usage: python scripts/extract_blendshapes.py recordings/take_01 recordings/take_02 ...
(each arg is the take path without extension). Writes <take>_blendshapes.csv and
adds it to <take>.faceanim.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json, sys
from pathlib import Path

from facepipeline.facial_au.blendshape_extraction import extract_blendshape_curves
from facepipeline.io import save_facs_csv

for stem in sys.argv[1:]:
    stem = Path(stem)
    out = stem.with_name(stem.name + "_blendshapes.csv")
    print(f"{stem.name}: extracting...")
    names, curves = extract_blendshape_curves(stem.with_suffix(".mp4"),
                                              on_progress=lambda f: print(f"  {f:.0%}", end="\r"))
    save_facs_csv(out, names, curves)
    proj = stem.with_suffix(".faceanim")
    if proj.exists():
        m = json.loads(proj.read_text())
        m["blendshapes_csv"] = out.name
        proj.write_text(json.dumps(m, indent=2))
