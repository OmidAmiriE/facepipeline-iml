"""Joins RAVDESS audio-only speech clips (03-01-...) into one labelled audio-only test take.

Filename: modality-channel-emotion-intensity-statement-repetition-actor.wav
(see make_ravdess_take.py for the number meanings). The Audio_Speech_Actors package covers all 24
actors; odd actor numbers are male, even are female.

Writes into recordings/: <name>.wav (16 kHz mono), <name>_emotion_keyframes.json (the emotion labels
taken from the filenames), <name>_labels.txt (what is where), and <name>.faceanim. Open that with
"Open project": the orange "final emotion" curve is then the TRUE label for every clip, and ticking
"Model face" gives the model's face plus its own emotion guess (magenta) to compare against it.

Examples (run from the project folder, in the panel's Python environment):
  python scripts/make_ravdess_audio_take.py recordings/Audio_Speech_Actors_01-24 --actors 1
  python scripts/make_ravdess_audio_take.py recordings/Audio_Speech_Actors_01-24 --actors 2 3 4 --reps 2
Add --extract to also run the full analysis (transcript etc.) now; without it, Model face analyses
the sound fresh when you tick it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import subprocess
import tempfile
import wave

import numpy as np

from make_ravdess_take import EMOTIONS, NORMAL_SCALE, SHORT, VA


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio_dir", help="the Audio_Speech_Actors_01-24 folder (containing Actor_01 ... Actor_24)")
    ap.add_argument("--actors", type=int, nargs="+", default=[1], help="actor numbers 1-24 (default 1)")
    ap.add_argument("--statement", type=int, default=2, choices=(1, 2), help="1 Kids, 2 Dogs (default 2)")
    ap.add_argument("--intensity", type=int, default=2, choices=(1, 2), help="1 normal, 2 strong (default 2)")
    ap.add_argument("--reps", type=int, nargs="+", default=[1], choices=(1, 2), help="repetitions to use (default 1)")
    ap.add_argument("--emotions", type=int, nargs="+", default=list(EMOTIONS), help="emotion numbers 1-8 (default all)")
    ap.add_argument("--name", default=None, help="output take name")
    ap.add_argument("--out-dir", default="recordings")
    ap.add_argument("--extract", action="store_true", help="also run the full analysis now")
    args = ap.parse_args()

    root = Path(args.audio_dir)
    clips = []  # (path, emotion name, intensity, actor)
    for actor in args.actors:
        folder = root / f"Actor_{actor:02d}"
        if not folder.is_dir():
            folder = root  # allow pointing straight at one actor's folder
        for rep in args.reps:
            for emo in args.emotions:
                inten = 1 if emo == 1 else args.intensity
                found = sorted(folder.glob(f"03-01-{emo:02d}-{inten:02d}-{args.statement:02d}-{rep:02d}-{actor:02d}.wav"))
                if not found:
                    print(f"[skip] actor {actor}: no clip for emotion {emo} intensity {inten} rep {rep}")
                    continue
                clips.append((found[0], EMOTIONS[emo], inten, actor))
    if not clips:
        raise SystemExit("No matching clips found - check the folder path.")
    name = args.name or "ravdess_audio_a" + "-".join(f"{a:02d}" for a in args.actors) + \
        f"_s{args.statement}_r{''.join(map(str, args.reps))}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / f"{name}.wav"

    # Convert every clip to 16 kHz mono, then join the samples.
    chunks, durations = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (path, _, _, _) in enumerate(clips):
            conv = Path(tmp) / f"c{i:03d}.wav"
            proc = subprocess.run(["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", "16000",
                                   "-acodec", "pcm_s16le", str(conv)], capture_output=True, text=True)
            if proc.returncode != 0:
                tail = "\n".join((proc.stderr or "").strip().splitlines()[-6:])
                raise SystemExit(f"ffmpeg failed converting {path.name} (exit {proc.returncode}):\n{tail}")
            with wave.open(str(conv)) as w:
                chunks.append(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16))
                durations.append(w.getnframes() / w.getframerate())
    with wave.open(str(wav_out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.concatenate(chunks).tobytes())
    print(f"{len(clips)} clips, {sum(durations):.1f} s total -> {wav_out}")

    # Emotion labels from the filenames (same placements as make_ravdess_take.py).
    keyframes, t0, lines = [], 0.0, []
    for (path, emo, inten, actor), d in zip(clips, durations):
        scale = 1.0 if (emo == "neutral" or inten == 2) else NORMAL_SCALE
        v, a = VA[emo][0] * scale, VA[emo][1] * scale
        for t in (t0 + 0.15, max(t0 + 0.16, t0 + d - 0.15)):
            keyframes.append({"t": round(t, 3), "v": v, "a": a, "label": SHORT.get(emo, emo)})
        lines.append(f"{t0:7.2f}-{t0 + d:7.2f}s  actor {actor:02d}  {emo:<9} {'strong' if inten == 2 else 'normal'}  {path.name}")
        t0 += d
    kf_path = out_dir / f"{name}_emotion_keyframes.json"
    kf_path.write_text(json.dumps(keyframes, indent=2))
    (out_dir / f"{name}_labels.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    from facepipeline.io import save_project_file
    project = out_dir / f"{name}.faceanim"
    save_project_file(project, video=None, audio=wav_out, edits={"emotion_keyframes_json": kf_path})

    if args.extract:
        from facepipeline.capture.enrollment_session import reprocess_take
        from facepipeline.config import load_settings
        s = load_settings()
        reprocess_take(
            video_path=None, audio_path=wav_out, out_dir=out_dir, out_name=name, transcript=None,
            window=s["window_seconds"], hop=s["hop_seconds"], whisper_model=s["whisper_model"],
            openface_exe=s["openface_exe"], skip_ser=s["skip_ser"], skip_audio_features=s["skip_audio_features"],
            skip_text_emotion=s["skip_text_emotion"], nrc_vad_lexicon_path=s["nrc_vad_lexicon_path"],
            hsemotion_model=s["hsemotion_model"], face_sample_fps=s["face_sample_fps"])
    print(f"\nDone. In the panel: Open project -> {project}")


if __name__ == "__main__":
    main()
