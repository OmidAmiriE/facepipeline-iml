"""Joins RAVDESS speech clips into one labelled test take (video + audio + emotion keyframes).

RAVDESS filenames: modality-channel-emotion-intensity-statement-repetition-actor.mp4
  modality 01 = video with sound (02 = video only, no sound - not used here)
  emotion  01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised
  intensity 01 normal, 02 strong (neutral only has normal)
  statement 01 "Kids are talking by the door", 02 "Dogs are sitting by the door"

The clips are joined (one per emotion) into <name>.mp4 / <name>.wav in recordings/, the emotion
keyframes are written from the filenames (so there is nothing to hand-correct), the usual
extraction runs, and everything is linked in <name>.faceanim. Open that with "Open project".

Examples (run from the project folder, with the same Python you use for the panel):
  python scripts/make_ravdess_take.py recordings/Video_Speech_Actor_01/Actor_01 --reps 1 --name ravdess_a01_train
  python scripts/make_ravdess_take.py recordings/Video_Speech_Actor_01/Actor_01 --reps 2 --name ravdess_a01_test
Train on the first, then tick "Model face" on the second to see how it does on clips it never saw.
Add --no-extract to only build the video/audio/keyframes (extraction can then be run from the panel).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import subprocess

EMOTIONS = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
# Rough (valence, arousal) placements on the same circumplex the panel uses; the first four match
# the panel's own VA_MAP. These are assumptions, not ground truth - adjust if you disagree.
VA = {
    "neutral": (0.0, -0.05), "calm": (0.35, -0.5), "happy": (0.55, 0.5), "sad": (-0.45, -0.45),
    "angry": (-0.5, 0.55), "fearful": (-0.6, 0.4), "disgust": (-0.5, 0.15), "surprised": (0.25, 0.65),
}
SHORT = {"neutral": "neu", "happy": "hap", "angry": "ang"}
NORMAL_SCALE = 0.6  # "normal" intensity clips sit closer to the centre than "strong" ones


def probe(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(path)],
        text=True)
    streams = json.loads(out)["streams"]
    d = {s["codec_type"]: float(s.get("duration") or 0) for s in streams}
    if not d.get("audio"):
        raise SystemExit(f"{path.name} has no sound track - use the files starting 01-01-, not 02-01-.")
    return min(d["video"], d["audio"]) if d.get("video") else d["audio"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("actor_dir", help="folder with the actor's .mp4 files")
    ap.add_argument("--statement", type=int, default=2, choices=(1, 2), help="1 Kids, 2 Dogs (default 2)")
    ap.add_argument("--intensity", type=int, default=2, choices=(1, 2), help="1 normal, 2 strong (default 2)")
    ap.add_argument("--reps", type=int, nargs="+", default=[1], choices=(1, 2), help="repetitions to use (default 1)")
    ap.add_argument("--emotions", type=int, nargs="+", default=list(EMOTIONS), help="emotion numbers 1-8 (default all)")
    ap.add_argument("--name", default=None, help="output take name (default ravdess_a<actor>_s<statement>_r<reps>)")
    ap.add_argument("--out-dir", default="recordings")
    ap.add_argument("--no-extract", action="store_true", help="skip the analysis passes")
    args = ap.parse_args()

    actor_dir = Path(args.actor_dir)
    clips = []  # (path, emotion name, intensity)
    for rep in args.reps:
        for emo in args.emotions:
            inten = 1 if emo == 1 else args.intensity
            matches = sorted(actor_dir.glob(f"01-01-{emo:02d}-{inten:02d}-{args.statement:02d}-{rep:02d}-*.mp4"))
            if not matches:
                print(f"[skip] no clip for emotion {emo} intensity {inten} statement {args.statement} rep {rep}")
                continue
            clips.append((matches[0], EMOTIONS[emo], inten))
    if not clips:
        raise SystemExit("No matching clips found.")
    actor = clips[0][0].stem.split("-")[-1]
    name = args.name or f"ravdess_a{actor}_s{args.statement}_r{''.join(map(str, args.reps))}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video, wav = out_dir / f"{name}.mp4", out_dir / f"{name}.wav"

    durations = [probe(c[0]) for c in clips]
    print(f"{len(clips)} clips, {sum(durations):.1f} s total")

    # Join: first re-encode each clip to the same size / frame rate / audio format, then stick the
    # results together. (Two simple steps are more robust than one big ffmpeg filter.)
    import tempfile

    def run(cmd, what):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-8:])
            raise SystemExit(f"ffmpeg failed while {what} (exit {proc.returncode}).\nLast lines from ffmpeg:\n{tail}")

    # Some ffmpeg builds (e.g. yours) have no x264 encoder; fall back to the built-in MPEG-4 one.
    try:
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        raise SystemExit("ffmpeg was not found on PATH.")
    if "libx264" in encoders:
        vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    else:
        print("[note] this ffmpeg has no libx264; using its built-in MPEG-4 video encoder instead.")
        vcodec = ["-c:v", "mpeg4", "-q:v", "3"]

    print("Joining clips with ffmpeg...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        listing = []
        for i, (path, _, _) in enumerate(clips):
            norm = tmp / f"c{i:02d}.mp4"
            run(["ffmpeg", "-y", "-i", str(path), "-vf", "scale=960:540,fps=30,setsar=1",
                 *vcodec, "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k", str(norm)],
                f"converting {path.name}")
            listing.append(f"file '{norm.as_posix()}'")
        (tmp / "list.txt").write_text("\n".join(listing) + "\n")
        run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-c", "copy",
             str(video)], "joining the clips")
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(wav)],
        "extracting the audio")
    total = probe(video)
    if abs(total - sum(durations)) > 0.5:
        print(f"[warn] joined length {total:.1f}s differs from the sum of clips {sum(durations):.1f}s; "
              f"labels near the end may be slightly off.")

    # Emotion keyframes straight from the filenames: held across each clip, switching between clips.
    keyframes, t0, lines = [], 0.0, []
    for (path, emo, inten), d in zip(clips, durations):
        scale = 1.0 if (emo == "neutral" or inten == 2) else NORMAL_SCALE
        v, a = (VA[emo][0] * scale, VA[emo][1] * scale)
        label = SHORT.get(emo, emo)
        for t in (t0 + 0.15, max(t0 + 0.16, t0 + d - 0.15)):
            keyframes.append({"t": round(t, 3), "v": v, "a": a, "label": label})
        lines.append(f"{t0:6.2f}-{t0 + d:6.2f}s  {emo:<9} {'strong' if inten == 2 else 'normal'}  {path.name}")
        t0 += d
    kf_path = out_dir / f"{name}_emotion_keyframes.json"
    kf_path.write_text(json.dumps(keyframes, indent=2))
    (out_dir / f"{name}_labels.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Link the keyframes in the project file first, so the extraction below keeps that link.
    from facepipeline.io import save_project_file
    project = out_dir / f"{name}.faceanim"
    save_project_file(project, video=video, audio=wav, edits={"emotion_keyframes_json": kf_path})

    if not args.no_extract:
        from facepipeline.capture.enrollment_session import reprocess_take
        from facepipeline.config import load_settings
        s = load_settings()
        reprocess_take(
            video_path=video, audio_path=wav, transcript=None,
            window=s["window_seconds"], hop=s["hop_seconds"], whisper_model=s["whisper_model"],
            openface_exe=s["openface_exe"], skip_ser=s["skip_ser"], skip_facs=s["skip_facs"],
            skip_audio_features=s["skip_audio_features"], skip_text_emotion=s["skip_text_emotion"],
            nrc_vad_lexicon_path=s["nrc_vad_lexicon_path"], skip_face_emotion=s["skip_face_emotion"],
            hsemotion_model=s["hsemotion_model"], face_sample_fps=s["face_sample_fps"])
    print(f"\nDone. In the panel: Open project -> {project}")


if __name__ == "__main__":
    main()
