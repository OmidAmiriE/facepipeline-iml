"""
Turns one CREMA-D actor's clips into a training take and a test take for the panel.

    python scripts/prepare_crema.py --actor 1001

Steps (each can be skipped if it has already been done):
  1. Stitch: joins the actor's clips (VideoFlash/<actor>_*.flv) into recordings/crema_<actor>_train.mp4 and
     recordings/crema_<actor>_test.mp4 (+ a 16 kHz mono .wav for each), and writes <name>_labels.json with each
     clip's time span and its acted emotion and intensity. The test take holds out whole sentences (by default
     TSI and WSI, about 15% of the clips), so no sentence in the test take was heard in training.
  2. Analyse: runs the usual analysis on each take (speech emotion, voice features, transcript, text emotion,
     face tracking, face emotion) - the same as opening a new video in the panel.
  3. Emotion from the labels: writes each take's corrected emotion curve (<name>_emotion_keyframes.json, which
     training uses) as a blend of the acted label and the speech-emotion guess:
         final = w * label + (1 - w) * speech guess      (w = --label-weight, default 0.7)
     The label's position is scaled by the clip's intensity (LO 0.5, MD 0.75, HI 1.0, unspecified 0.75).
     You can still correct the curve in the panel afterwards; Save edits keeps your version.

Then: in the panel, Train model and pick crema_<actor>_train.faceanim. Test with crema_<actor>_test.

Needs ffmpeg/ffprobe on PATH. Step 1 uses only the standard library, so it can run anywhere; steps 2-3 need the
project's environment (run from the project folder: python scripts/prepare_crema.py ...).
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

# acted emotion -> (valence, arousal) at full intensity (same places as the panel's emotion names)
LABEL_VA = {"ANG": (-0.51, 0.59), "DIS": (-0.60, 0.35), "FEA": (-0.64, 0.60),
            "HAP": (0.81, 0.51), "NEU": (0.0, 0.0), "SAD": (-0.63, -0.27)}
LABEL_NAME = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
INTENSITY = {"LO": 0.5, "MD": 0.75, "HI": 1.0, "XX": 0.75}
CLIP_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.flv$")


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {(p.stderr or '').strip().splitlines()[-1:]}")
    return p.stdout


def has_encoder(name):
    try:
        return name in run(["ffmpeg", "-hide_banner", "-encoders"])
    except Exception:
        return False


def stitch(clips, out_base):
    """Joins clips (list of (path, sentence, emotion, intensity)) into out_base.mp4/.wav + _labels.json.
    Every clip is cut to a whole number of frames at 29.97 fps, with its sound cut or padded to exactly the same
    length, so the clip boundaries in the labels file match the joined take to the frame."""
    out_mp4, out_wav = out_base.with_suffix(".mp4"), out_base.with_suffix(".wav")
    vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"] if has_encoder("libx264") else \
        ["-c:v", "mpeg4", "-q:v", "2"]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    parts, labels, t = [], [], 0.0
    for i, (path, sent, emo, inten) in enumerate(clips):
        cmd += ["-i", str(path)]
        vdur = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                    "-of", "csv=p=0", str(path)]).strip().split(",")[0]
        if vdur in ("", "N/A"):
            vdur = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                        str(path)]).strip()
        n = max(1, int(float(vdur) * 30000 / 1001))  # whole frames that fit in the clip's picture
        d = n * 1001 / 30000
        parts.append(f"[{i}:v:0]fps=30000/1001,scale=480:360,setsar=1,format=yuv420p,"
                     f"trim=end_frame={n},setpts=PTS-STARTPTS[v{i}];"
                     f"[{i}:a:0]aresample=44100,aformat=channel_layouts=mono,apad,"
                     f"atrim=end={d:.6f},asetpts=PTS-STARTPTS[a{i}];")
        labels.append({"clip": path.stem, "start_s": round(t, 3), "end_s": round(t + d, 3), "sentence": sent,
                       "emotion": LABEL_NAME[emo], "code": emo, "intensity": inten})
        t += d
    graph = "".join(parts) + "".join(f"[v{i}][a{i}]" for i in range(len(clips))) + \
        f"concat=n={len(clips)}:v=1:a=1[v][a]"
    run(cmd + ["-filter_complex", graph, "-map", "[v]", "-map", "[a]"] + vcodec
        + ["-c:a", "aac", "-b:a", "160k", str(out_mp4)])
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_mp4), "-vn", "-ac", "1",
         "-ar", "16000", "-acodec", "pcm_s16le", str(out_wav)])
    with open(str(out_base) + "_labels.json", "w") as f:
        json.dump({"source": "CREMA-D", "clips": labels}, f, indent=1)
    print(f"  {out_mp4.name}: {len(clips)} clips, {t:.1f} s")


def label_at(labels, t):
    """(v, a) of the acted label at time t (scaled by intensity), from the clip that contains t (or the nearest)."""
    best = min(labels, key=lambda c: 0 if c["start_s"] <= t < c["end_s"] else
               min(abs(t - c["start_s"]), abs(t - c["end_s"])))
    v, a = LABEL_VA[best["code"]]
    s = INTENSITY.get(best["intensity"], 0.75)
    return v * s, a * s, best["emotion"]


def analyse_and_label(name, out_dir, label_weight):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from facepipeline.capture.enrollment_session import reprocess_take
    from facepipeline.config import load_settings
    from facepipeline.io import load_emotion_csv, save_keyframes_json

    video, audio = out_dir / f"{name}.mp4", out_dir / f"{name}.wav"
    st = load_settings()
    print(f"  analysing {name} (this takes a few minutes)...")
    reprocess_take(video_path=str(video), audio_path=str(audio), out_dir=str(out_dir), out_name=name, transcript=None,
                   window=st["window_seconds"], hop=st["hop_seconds"], whisper_model=st["whisper_model"],
                   openface_exe=st["openface_exe"], skip_ser=False, skip_facs=st["skip_facs"],
                   skip_audio_features=False, skip_text_emotion=st["skip_text_emotion"],
                   nrc_vad_lexicon_path=st["nrc_vad_lexicon_path"], skip_face_emotion=st["skip_face_emotion"],
                   hsemotion_model=st["hsemotion_model"], face_sample_fps=st["face_sample_fps"],
                   on_status=lambda m: print("   ", m))
    with open(out_dir / f"{name}_labels.json") as f:
        labels = json.load(f)["clips"]
    ser = load_emotion_csv(out_dir / f"{name}_emotion_curve.csv")
    if not ser:
        raise RuntimeError(f"{name}: no speech-emotion guess was made")
    w = label_weight
    final = []
    for k in ser:
        lv, la, lname = label_at(labels, k["t"])
        final.append({"t": k["t"], "v": round(w * lv + (1 - w) * k["v"], 4), "a": round(w * la + (1 - w) * k["a"], 4),
                      "label": lname, "confidence": 1.0})
    kf_path = out_dir / f"{name}_emotion_keyframes.json"
    save_keyframes_json(kf_path, final)
    proj = out_dir / f"{name}.faceanim"
    with open(proj) as f:
        manifest = json.load(f)
    manifest.setdefault("edits", {})["emotion_keyframes_json"] = kf_path.name
    with open(proj, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  {name}: emotion curve from the labels ({w:.0%} label, {1 - w:.0%} speech guess) -> {kf_path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", default=os.environ.get("CREMA_D_VIDEOFLASH"),
                    help="path to CREMA-D VideoFlash folder (or set CREMA_D_VIDEOFLASH)")
    ap.add_argument("--actor", default="1001")
    ap.add_argument("--test-sentences", default="TSI,WSI",
                    help="sentence codes kept for the test take (2 of 12 is about 15%%, 3 about 22%%)")
    ap.add_argument("--label-weight", type=float, default=0.7, help="share of the acted label in the emotion curve")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--stitch-only", action="store_true", help="only join the clips (step 1)")
    ap.add_argument("--skip-stitch", action="store_true", help="the joined takes already exist")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"train": f"crema_{args.actor}_train", "test": f"crema_{args.actor}_test"}
    if not args.skip_stitch:
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            sys.exit("ffmpeg and ffprobe need to be on PATH.")
        if not args.src:
            sys.exit("Pass --src path/to/CREMA-D/VideoFlash (or set CREMA_D_VIDEOFLASH).")
        src = Path(args.src)
        clips = []
        for p in sorted(src.glob(f"{args.actor}_*.flv")):
            m = CLIP_RE.match(p.name)
            if not m:
                continue
            if p.stat().st_size < 2048:
                sys.exit(f"{p.name} is only a Git LFS placeholder - run: git lfs pull --include \"VideoFlash/{args.actor}_*\"")
            clips.append((p, m.group(2), m.group(3), m.group(4)))
        if not clips:
            sys.exit(f"No clips for actor {args.actor} in {src}")
        held = {s.strip().upper() for s in args.test_sentences.split(",") if s.strip()}
        order = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5}
        key = lambda c: (c[1], order.get(c[2], 9), c[3])
        test = sorted([c for c in clips if c[1] in held], key=key)
        train = [c for c in clips if c[1] not in held]
        # mix the training clips (fixed seed) so neighbouring windows aren't always the same sentence
        random.Random(int(args.actor)).shuffle(train)
        print(f"Actor {args.actor}: {len(train)} training clips, {len(test)} test clips "
              f"({len(test) / len(clips):.0%}, sentences {', '.join(sorted(held))})")
        stitch(train, out_dir / names["train"])
        stitch(test, out_dir / names["test"])
    if args.stitch_only:
        print("Joined. Run again with --skip-stitch to analyse and add the emotion curves.")
        return
    for name in names.values():
        analyse_and_label(name, out_dir, args.label_weight)
    print(f"\nReady. In the panel: Train model -> {names['train']}.faceanim; test on {names['test']}.")


if __name__ == "__main__":
    main()
