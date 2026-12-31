"""
Turns the exhibition's consented visitor recordings (exhibition/recordings/visitor_*.mp4 + .wav) into normal takes
(.faceanim) that the panel can open, correct and train on. Already-processed ones are skipped.

    python exhibition/process_recordings.py

Run it after the festival (it is slow: the full analysis runs on each recording). Each recording's .json says
when consent was given and, if the visitor taught the face, the emotion they chose.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from facepipeline.capture.enrollment_session import reprocess_take  # noqa: E402
from facepipeline.config import load_settings  # noqa: E402


def main():
    rec_dir = HERE / "recordings"
    st = load_settings()
    todo = [v for v in sorted(rec_dir.glob("visitor_*.mp4"))
            if v.with_suffix(".wav").exists() and not v.with_suffix(".faceanim").exists()]
    print(f"{len(todo)} recording(s) to analyse in {rec_dir}")
    for v in todo:
        print(f"- {v.name}")
        try:
            reprocess_take(
                video_path=v, audio_path=v.with_suffix(".wav"), out_dir=rec_dir, out_name=v.stem, transcript=None,
                window=st["window_seconds"], hop=st["hop_seconds"], whisper_model=st["whisper_model"],
                openface_exe=st["openface_exe"], skip_ser=st["skip_ser"], skip_facs=st["skip_facs"],
                skip_audio_features=st["skip_audio_features"], skip_text_emotion=st["skip_text_emotion"],
                nrc_vad_lexicon_path=st["nrc_vad_lexicon_path"], skip_face_emotion=st["skip_face_emotion"],
                hsemotion_model=st["hsemotion_model"], face_sample_fps=st["face_sample_fps"],
                on_status=lambda m: print("   ", m))
        except Exception as e:
            print(f"   failed: {e}")
    print("Done. Open them in the panel with 'Load existing take'.")


if __name__ == "__main__":
    main()
