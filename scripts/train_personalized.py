"""Train the personalized KNN on corrected takes and save it.

Usage: python scripts/train_personalized.py recordings/take_01.faceanim recordings/take_02.faceanim ...
       [--out models/personalized_knn.joblib]
Takes with no saved emotion corrections or no blendshape CSV are skipped, with the reason printed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from pathlib import Path

from facepipeline.models.personalized_knn import train_from_projects

ap = argparse.ArgumentParser()
ap.add_argument("projects", nargs="+")
ap.add_argument("--out", default="models/personalized_knn.joblib")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--emotion-weight", type=float, default=3.0)
args = ap.parse_args()

model, report = train_from_projects(args.projects, n_neighbors=args.k, emotion_weight=args.emotion_weight)
for name, n in report["used"]:
    print(f"used    {name}: {n} windows")
for reason in report["skipped"]:
    print(f"SKIPPED {reason}")
if model is None:
    raise SystemExit("No usable takes - nothing trained.")
hc = report.get("head_check")
if hc:
    verdict = "better" if hc["model"] < hc["still"] else "NOT better"
    print(f"Head movement, held-out take error: model {hc['model']:.3f} vs head held still {hc['still']:.3f} "
          f"({verdict} than still, {hc['takes']} takes)")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
model.save(args.out)
print(f"Trained on {report['rows']} windows from {len(report['used'])} take(s) -> {args.out}")
