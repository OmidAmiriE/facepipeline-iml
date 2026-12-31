"""
Thin CLI wrapper for Whisper transcription (word-level timestamps via stable-ts).

Run:
    python scripts/transcribe_audio.py --audio recordings/enrollment_001.wav

By default writes recordings/enrollment_001_transcript.json next to the
audio file, unless --out is given. That JSON is what the practitioner
should edit if Whisper mis-transcribes a word - the "words" list keeps its
timestamps if you only touch the "word" text, or the "text"/"segments"
fields if you just want to fix the readable transcript.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facepipeline.config import DEFAULT_WHISPER_MODEL
from facepipeline.io import save_transcript_json
from facepipeline.speech_to_text.whisper_transcribe import transcribe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="path to a .wav file to transcribe")
    parser.add_argument("--out", default=None, help="output transcript JSON path (default: <audio>_transcript.json)")
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL, help="Whisper model size (tiny/base/small/medium/large)")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    out_path = Path(args.out) if args.out else audio_path.with_name(audio_path.stem + "_transcript.json")

    result = transcribe(audio_path, model_size=args.model)

    print(f"\n--- Transcript ({len(result['words'])} words) ---")
    print(result["text"])

    save_transcript_json(out_path, result)


if __name__ == "__main__":
    main()
