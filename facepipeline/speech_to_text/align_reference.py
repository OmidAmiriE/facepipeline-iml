"""
Reference-text alignment ("alignment mode"): when the practitioner already
knows exactly what was said (a scripted enrollment take), we don't need
Whisper to guess the words - only to time them. This module keeps the
practitioner's exact script text and reassigns Whisper's word-level
timestamps onto it, instead of trusting Whisper's own transcription.

This is a lightweight stand-in for a true forced aligner (Montreal Forced
Aligner is the planned heavier/more accurate replacement - see the note in
whisper_transcribe.py). It works by sequence-matching normalized tokens
(lowercased, punctuation-stripped) between the script and Whisper's
transcription:
  - Runs of words Whisper got right (or close enough for token-matching)
    inherit those words' timestamps directly.
  - Runs where Whisper's wording diverges from the script (mumbled words,
    filler words, mis-recognitions) get their timing evenly distributed
    across whatever time span Whisper *did* assign to that stretch of
    audio, or linearly interpolated between the nearest confidently-timed
    neighbors if Whisper produced nothing usable there at all.

It also reports a match_ratio (0..1) between the script and what Whisper
actually heard - a low ratio is a signal the take deviated from the script
enough that the timing/alignment may be unreliable, worth flagging to the
practitioner rather than silently trusting it (see this project's note
about MFA's blind spot: a forced aligner has no way to notice when the
audio doesn't match the given text - this at least surfaces that risk).
"""

import difflib
import re


def _normalize(word: str) -> str:
    """Lowercase and strip punctuation for matching purposes only."""
    return re.sub(r"[^\w']", "", word).lower()


def _split_reference(reference_text: str):
    """Splits the script into words, keeping original casing/punctuation for output."""
    return reference_text.split()


def align_reference_text(reference_text: str, whisper_words: list):
    """
    reference_text: the known script, exactly as it should appear in the output.
    whisper_words: [{"word", "start", "end"}, ...] from whisper_transcribe.transcribe().

    Returns {"words": [{"word", "start", "end"}, ...], "match_ratio": float}.
    "words" has exactly one entry per word in reference_text, in order, each
    with a best-effort start/end time.
    """
    ref_words = _split_reference(reference_text)
    ref_norm = [_normalize(w) for w in ref_words]
    whisper_norm = [_normalize(w["word"]) for w in whisper_words]

    matcher = difflib.SequenceMatcher(None, ref_norm, whisper_norm, autojunk=False)
    match_ratio = matcher.ratio()

    # anchored[i] = (start, end) once resolved, else None - one slot per ref word
    anchored = [None] * len(ref_words)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if i1 == i2:
            continue  # whisper words with no corresponding script words (e.g. filler) - nothing to assign
        if j2 - j1 == i2 - i1 and j2 > j1:
            # one-to-one correspondence (an "equal" block, or a same-length "replace") -
            # each ref word gets its matching whisper word's own exact timestamp, not a
            # redistributed share of the block, so correctly-recognized words keep their
            # real (often uneven) durations instead of being smeared into equal slices.
            for k in range(i2 - i1):
                w = whisper_words[j1 + k]
                anchored[i1 + k] = (w["start"], w["end"])
        elif j2 > j1:
            # lengths differ (whisper split/merged words relative to the script) - we only
            # know the total time span whisper gave this stretch of audio, so spread it
            # evenly across the ref words here as a best-effort approximation.
            block_start = whisper_words[j1]["start"]
            block_end = whisper_words[j2 - 1]["end"]
            n = i2 - i1
            span = max(block_end - block_start, 1e-6)
            step = span / n
            for k in range(n):
                start = block_start + k * step
                end = block_start + (k + 1) * step
                anchored[i1 + k] = (start, end)
        # else: j1 == j2, whisper has nothing here (e.g. it dropped these words entirely) -
        # leave as None for the interpolation pass below

    # Fill any unresolved ref words by interpolating between the nearest anchored neighbors.
    n = len(anchored)
    i = 0
    while i < n:
        if anchored[i] is not None:
            i += 1
            continue
        j = i
        while j < n and anchored[j] is None:
            j += 1
        # unresolved run is [i, j)
        prev_end = anchored[i - 1][1] if i > 0 else 0.0
        next_start = anchored[j][0] if j < n else prev_end + 0.5 * (j - i)
        span = max(next_start - prev_end, 1e-6)
        step = span / (j - i)
        for k in range(i, j):
            start = prev_end + (k - i) * step
            end = prev_end + (k - i + 1) * step
            anchored[k] = (start, end)
        i = j

    words = [
        {"word": ref_words[k], "start": float(anchored[k][0]), "end": float(anchored[k][1])}
        for k in range(n)
    ]
    return {"words": words, "match_ratio": float(match_ratio)}
