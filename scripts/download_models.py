"""
Downloads the pretrained models the pipeline uses, once, so the first extraction or training doesn't pause to fetch them.
Run by SetupNewPC.cmd or manually; safe to run again (anything already downloaded is reused from cache).

    python scripts/download_models.py               everything (MediaPipe, speech emotion, transcript, face emotion)
    python scripts/download_models.py --model-only  only what using a trained model needs (speech emotion)

It downloads the MediaPipe Face Landmarker bundle into the project root (if missing) and loads each neural model
through the app's own loader into the standard caches (Hugging Face, Whisper, HSEmotion). A failure is reported
but does not stop the remaining downloads.
"""

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def step(name, fn):
    print(f"  {name}...", flush=True)
    t = time.time()
    try:
        fn()
        print(f"    ok ({time.time() - t:.0f} s)", flush=True)
        return True
    except Exception as e:
        print(f"    could not download now ({type(e).__name__}: {e}) - it will be fetched on first use instead",
              flush=True)
        return False


def main():
    model_only = "--model-only" in sys.argv
    from facepipeline.config import DEFAULT_MEDIAPIPE_MODEL_PATH, MEDIAPIPE_MODEL_URL, load_settings
    st = load_settings()
    print("Downloading the analysis models (a few hundred MB, needs internet):", flush=True)

    def mediapipe_landmarker():
        dst = ROOT / DEFAULT_MEDIAPIPE_MODEL_PATH
        if dst.exists() and dst.stat().st_size > 100_000:
            return
        tmp = dst.with_suffix(".task.part")
        urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, tmp)
        tmp.replace(dst)

    def speech_emotion():
        from facepipeline.emotion.speech_emotion import _get_classifier
        _get_classifier()

    def transcript():
        from facepipeline.speech_to_text.whisper_transcribe import _get_model
        _get_model(st.get("whisper_model") or "base")

    def face_emotion():
        from facepipeline.emotion.face_emotion import _get_hsemotion
        _get_hsemotion(st.get("hsemotion_model") or "enet_b0_8_best_afew")

    ok = [step("Speech emotion (SpeechBrain wav2vec2)", speech_emotion)]
    if not model_only:
        ok.append(step("Face tracking (MediaPipe Face Landmarker)", mediapipe_landmarker))
        ok.append(step(f"Transcript (Whisper '{st.get('whisper_model') or 'base'}')", transcript))
        ok.append(step("Face emotion (HSEmotion)", face_emotion))
    print("All models are ready." if all(ok) else "Done - see above for anything that will download later.")


if __name__ == "__main__":
    main()
