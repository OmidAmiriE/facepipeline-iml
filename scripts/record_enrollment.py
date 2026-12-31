"""
Enrollment recorder CLI: captures webcam video + microphone audio together,
then runs speech-emotion-recognition and Whisper transcription (or, in
alignment mode, retimes a known script onto the audio) on the result.

Run:
    python scripts/record_enrollment.py --seconds 10 --out enrollment_001

Alignment mode (you already know exactly what will be said):
    python scripts/record_enrollment.py --out enrollment_001 --reference-file script.txt

Re-run just the analysis passes on an already-recorded take (e.g. after
changing a setting), without recording again - the panel's "Re-run
extraction..." button does the same thing:
    python scripts/record_enrollment.py --reprocess recordings/enrollment_001.mp4

Controls (in the video window):
    's' - stop and save the take
    'q' - stop and DISCARD the take (recorded files are deleted, no analysis runs)
    'r' - toggle a live on-screen overlay: real-time face-emotion (HSEmotion)
          plus a real-time "FACS proxy" (MediaPipe blendshapes - not OpenFace's
          actual Action Units, which still only run offline after saving)
"""

import argparse
import sys
from pathlib import Path

import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facepipeline.capture.enrollment_session import reprocess_take, run_enrollment_take
from facepipeline.config import DEFAULT_WHISPER_MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="enrollment_clip", help="output filename prefix")
    parser.add_argument("--seconds", type=float, default=600, help="max recording length")
    parser.add_argument("--camera", type=int, default=0, help="camera device index")
    parser.add_argument("--device", type=int, default=None, help="audio input device index (see --list-devices)")
    parser.add_argument("--list-devices", action="store_true", help="print audio devices and exit")
    parser.add_argument("--skip-ser", action="store_true", help="skip automatic emotion mapping after recording")
    parser.add_argument("--window", type=float, default=2.0, help="SER window length in seconds")
    parser.add_argument("--hop", type=float, default=0.5, help="SER window hop/stride in seconds")
    parser.add_argument("--reference-text", default=None,
                        help="known script text - enables alignment mode (retimes this text onto the audio "
                             "instead of trusting Whisper's own transcription)")
    parser.add_argument("--reference-file", default=None,
                        help="path to a text file containing the known script - same effect as --reference-text, "
                             "takes priority if both are given")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL,
                        help="Whisper model size (tiny/base/small/medium/large)")
    parser.add_argument("--skip-facs", action="store_true",
                        help="skip OpenFace Action Unit extraction after recording")
    parser.add_argument("--openface-exe", default=None,
                        help="path to OpenFace's FeatureExtraction.exe (default: config.DEFAULT_OPENFACE_EXE)")
    parser.add_argument("--skip-audio-features", action="store_true",
                        help="skip openSMILE eGeMAPS audio-feature extraction after recording")
    parser.add_argument("--skip-text-emotion", action="store_true",
                        help="skip the text-emotion guess (NRC VAD Lexicon/VADER) after transcription")
    parser.add_argument("--nrc-vad-lexicon-path", default=None,
                        help="path to a downloaded NRC-VAD-Lexicon.txt (falls back to VADER if omitted)")
    parser.add_argument("--skip-face-emotion", action="store_true",
                        help="skip the independent face-emotion guess (HSEmotion) after recording")
    parser.add_argument("--hsemotion-model", default="enet_b0_8_best_afew",
                        help="HSEmotion model name (see facepipeline/emotion/face_emotion.py)")
    parser.add_argument("--face-sample-fps", type=float, default=5.0,
                        help="frames/sec to sample for the face-emotion pass")
    parser.add_argument("--reprocess", default=None, metavar="VIDEO_PATH",
                        help="re-run the analysis passes on this already-recorded video instead of "
                             "recording a new take (audio is assumed to be the same-named .wav next to it). "
                             "Re-transcribes too (--reference-text/--reference-file still apply) since the CLI "
                             "has no in-memory transcript to reuse, unlike the panel's Re-run extraction button")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        default_in, default_out = sd.default.device
        print(f"\nDefault input device index: {default_in}")
        print("Pick an index with '>' inputs listed, then rerun with --device N")
        return

    reference_text = args.reference_text
    if args.reference_file:
        reference_text = Path(args.reference_file).read_text()

    if args.reprocess:
        reprocess_take(
            video_path=args.reprocess,
            reference_text=reference_text,
            window=args.window,
            hop=args.hop,
            whisper_model=args.whisper_model,
            skip_ser=args.skip_ser,
            skip_facs=args.skip_facs,
            openface_exe=args.openface_exe,
            skip_audio_features=args.skip_audio_features,
            skip_text_emotion=args.skip_text_emotion,
            nrc_vad_lexicon_path=args.nrc_vad_lexicon_path,
            skip_face_emotion=args.skip_face_emotion,
            hsemotion_model=args.hsemotion_model,
            face_sample_fps=args.face_sample_fps,
        )
        return

    run_enrollment_take(
        out_name=args.out,
        out_dir="recordings",
        camera_index=args.camera,
        device=args.device,
        seconds=args.seconds,
        skip_ser=args.skip_ser,
        window=args.window,
        hop=args.hop,
        reference_text=reference_text,
        whisper_model=args.whisper_model,
        skip_facs=args.skip_facs,
        openface_exe=args.openface_exe,
        skip_audio_features=args.skip_audio_features,
        skip_text_emotion=args.skip_text_emotion,
        nrc_vad_lexicon_path=args.nrc_vad_lexicon_path,
        skip_face_emotion=args.skip_face_emotion,
        hsemotion_model=args.hsemotion_model,
        face_sample_fps=args.face_sample_fps,
    )


if __name__ == "__main__":
    main()
