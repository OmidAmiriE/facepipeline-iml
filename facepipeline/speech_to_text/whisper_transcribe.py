"""
Whisper transcription with word-level timestamps, via stable-ts.

Why stable-ts instead of plain openai-whisper: Whisper's own
`word_timestamps=True` is known to drift on longer clips. stable-ts wraps
the same Whisper model and post-processes its cross-attention weights into
materially more reliable word-level timestamps - which matters here because
those timestamps are the thing that lets a later stage carve the transcript
into time-aligned chunks matching the audio-SER windows (see
facepipeline/emotion/speech_emotion.py's analyze_windows sliding window).

The model is loaded lazily and cached at module level, same pattern as
facepipeline.emotion.speech_emotion, so repeated calls (many enrollment
takes, or later inference-time calls) don't reload the checkpoint each time.
"""

from pathlib import Path

from ..config import DEFAULT_WHISPER_MODEL
from .align_reference import align_reference_text

_model = None
_model_size = None


def _get_model(model_size: str = DEFAULT_WHISPER_MODEL):
    """Lazily loads and caches the Whisper model. Reloads only if the requested size changes."""
    global _model, _model_size
    if _model is None or _model_size != model_size:
        import stable_whisper

        _model = stable_whisper.load_model(model_size)
        _model_size = model_size
    return _model


def transcribe(audio_path: Path, model_size: str = DEFAULT_WHISPER_MODEL):
    """
    Transcribes an audio file and returns:
        {
            "text": "full transcript",
            "words": [{"word": str, "start": float, "end": float}, ...],
            "segments": [{"text": str, "start": float, "end": float}, ...],
        }

    "words" is what later stages (time-aligned text emotion, lip-sync
    phoneme timing) should key off. "segments" is coarser (sentence/clause
    level) and closer to what a practitioner would want to read and edit.
    """
    audio_path = Path(audio_path)
    model = _get_model(model_size)

    result = model.transcribe(str(audio_path))

    words = []
    segments = []
    for seg in result.segments:
        segments.append({
            "text": seg.text.strip(),
            "start": float(seg.start),
            "end": float(seg.end),
        })
        for w in seg.words:
            words.append({
                "word": w.word.strip(),
                "start": float(w.start),
                "end": float(w.end),
            })

    return {
        "text": result.text.strip(),
        "words": words,
        "segments": segments,
    }


def transcribe_or_align(audio_path: Path, reference_text: str = None, model_size: str = DEFAULT_WHISPER_MODEL):
    """
    The entry point enrollment recording should actually call.

    If reference_text is None: plain transcription (Whisper guesses the words).
    If reference_text is given ("alignment mode"): Whisper still times the
    audio, but the returned "words"/"text" are the practitioner's own script,
    retimed onto Whisper's timestamps via align_reference_text(). This is the
    right mode whenever the spoken text is already known in advance (a
    scripted enrollment take), since there's nothing for Whisper to
    transcribe that we don't already have.

    Returns the same shape as transcribe(), plus when reference_text is used:
      - "raw_whisper_text": what Whisper actually heard, for comparison
      - "match_ratio": 0..1, how closely that matched the script - a low
        value means the take deviated from the script enough that the
        alignment (and the take itself) may need a second look
      - "mode": "alignment" or "transcription"
    """
    result = transcribe(audio_path, model_size=model_size)

    if not reference_text:
        result["mode"] = "transcription"
        return result

    aligned = align_reference_text(reference_text, result["words"])
    return {
        "text": reference_text.strip(),
        "words": aligned["words"],
        "segments": result["segments"],
        "raw_whisper_text": result["text"],
        "match_ratio": aligned["match_ratio"],
        "mode": "alignment",
    }
