"""
Text-emotion guess (pipeline step 7): reads the aligned transcript's
word-level timestamps and produces a valence/arousal estimate per word
(analyze_words() - the one the panel actually uses) or per sliding window
(analyze_windows() - kept for anything that wants it on the same window/hop
grid as the SER/audio-feature passes).

analyze_words() is the natural fit for text: a word has its own real start
and end, so there's no reason to re-slice it into arbitrary window_seconds/
hop_seconds chunks the way audio has to be. Each row covers from the word's
own start until the *next* word begins (not just its own often sub-second
span), so the guess stays "active" through any trailing pause instead of
going stale the instant the word ends - this is what the panel draws as a
"text" bar on the timeline and what it shows while a word is being said.
It also means text-emotion no longer depends on the Window/Hop setting at
all: a very small window/hop (useful for SER/audio features) used to starve
analyze_windows() of any words per window and made the text guess look
flaky/near-zero for no real reason.

Two backends, both listed as acceptable in the pipeline doc:

  - NRC VAD Lexicon (preferred when available): a per-word lookup table of
    human-rated valence/arousal/dominance scores. This is the better match
    for what the doc asks for, but the lexicon's data file isn't
    redistributable through pip/npm/GitHub in a way this project can fetch
    automatically - the author's license requires requesting a copy
    directly (see http://saifmohammad.com/WebPages/nrc-vad.html, free for
    research use). Point config's "nrc_vad_lexicon_path" setting at the
    downloaded NRC-VAD-Lexicon.txt (tab-separated: word, valence, arousal,
    dominance, each 0..1) to use it.
  - VADER (fallback, always available - pip install vaderSentiment): a
    rule-based sentiment analyzer. It only gives a valence-like compound
    score, not a separate arousal axis, so arousal is approximated from
    the magnitude of that score (|compound|) - a much rougher signal than
    the NRC lexicon's independently-rated arousal, which is why NRC is
    preferred whenever its data file is present.

Either way this is explicitly a first-pass guess like the SER curve - the
practitioner corrects it by hand in the panel.
"""

from pathlib import Path

_lexicon_cache = {}  # path -> {word: (v, a)}
_vader = None


def _load_nrc_lexicon(path):
    """
    Parses a tab-separated NRC-VAD-Lexicon.txt (word\\tvalence\\tarousal\\tdominance,
    v1: each 0..1; v2: -1..1) into {word: (v, a)} with v/a on a -1..1 scale to match this
    project's VA_MAP convention (facepipeline.emotion.speech_emotion.VA_MAP).
    """
    path = str(path)
    if path in _lexicon_cache:
        return _lexicon_cache[path]
    raw = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            word = parts[0].strip().lower()
            try:
                v, a = float(parts[1]), float(parts[2])
            except ValueError:
                continue  # header row or malformed line
            raw[word] = (v, a)
    # v1 scores run 0..1 (rescaled here); v2 and later already run -1..1 (used as they are).
    already_signed = any(v < 0 or a < 0 for v, a in raw.values())
    lexicon = raw if already_signed else {w: ((v - 0.5) * 2.0, (a - 0.5) * 2.0) for w, (v, a) in raw.items()}
    _lexicon_cache[path] = lexicon
    return lexicon


def _get_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _vader = SentimentIntensityAnalyzer()
    return _vader


def _word_va_nrc(word, lexicon):
    return lexicon.get(word.strip().lower().strip(".,!?;:\"'"))


def _word_va_vader(word):
    """VADER is meant for whole sentences, but scoring one word at a time
    keeps this aligned to individual word timestamps like the NRC path.
    Arousal has no VADER equivalent, so it's approximated from |compound|."""
    scores = _get_vader().polarity_scores(word)
    compound = scores["compound"]
    if compound == 0.0:
        return None  # VADER found nothing emotional in this word - skip it, don't count it as neutral
    return (compound, abs(compound))


def analyze_windows(transcript, window_seconds: float = 2.0, hop_seconds: float = 0.5,
                     nrc_vad_lexicon_path=None):
    """
    transcript: the dict from whisper_transcribe.transcribe_or_align()
    (needs "words": [{"word","start","end"}, ...]).

    Returns a list of dicts: {"start_s", "end_s", "v", "a", "confidence"}.
    confidence here is the fraction of words in that window that the chosen
    backend actually had an opinion about (many function words carry no
    emotional charge either way and are skipped rather than treated as a
    confident "neutral").
    """
    words = transcript.get("words") or []
    if not words:
        return []

    lexicon = _load_nrc_lexicon(nrc_vad_lexicon_path) if nrc_vad_lexicon_path and Path(nrc_vad_lexicon_path).exists() else None
    backend = "nrc_vad" if lexicon else "vader"

    duration = max(w["end"] for w in words)
    rows = []
    start = 0.0
    while start < duration:
        end = min(start + window_seconds, duration)
        in_window = [w for w in words if start <= w["start"] < end]
        if in_window:
            hits = []
            for w in in_window:
                va = _word_va_nrc(w["word"], lexicon) if lexicon else _word_va_vader(w["word"])
                if va is not None:
                    hits.append(va)
            if hits:
                v = sum(h[0] for h in hits) / len(hits)
                a = sum(h[1] for h in hits) / len(hits)
                rows.append({
                    "start_s": start, "end_s": end, "v": v, "a": a,
                    "confidence": len(hits) / len(in_window),
                })
        start += hop_seconds

    if rows:
        print(f"Text-emotion: {len(rows)} windows via {backend} "
              f"({'NRC VAD lexicon' if backend == 'nrc_vad' else 'VADER fallback - no NRC lexicon file configured'})")
    return rows


def analyze_words(transcript, nrc_vad_lexicon_path=None):
    """
    Per-word variant of analyze_windows() - what the panel actually calls.
    One row for EVERY word (so the text guess is never blank just because a sentence is
    neutral): words the backend scores get their own reading (confidence 1.0); with VADER, words
    with no charge of their own take their sentence's reading (confidence 0.5), or neutral (0,0)
    with confidence 0.0 if the sentence is neutral too; with NRC, words missing from the lexicon
    are neutral with confidence 0.0. Each row covers from that word's own start
    until the *next* word begins - so the guess stays "active" through any
    pause after the word, not just for its own span. The last word's row
    just covers its own [start, end], since there's no next word to extend
    into.

    Returns a list of dicts: {"start_s", "end_s", "v", "a", "label",
    "confidence"} (1.0 = the word's own score, 0.5 = borrowed from its sentence, 0.0 = no opinion,
    shown as neutral). Saved/loaded with the
    same save_va_curve_csv/load_va_curve_csv as analyze_windows()'s output.
    """
    words = transcript.get("words") or []
    if not words:
        return []

    lexicon = _load_nrc_lexicon(nrc_vad_lexicon_path) if nrc_vad_lexicon_path and Path(nrc_vad_lexicon_path).exists() else None
    backend = "nrc_vad" if lexicon else "vader"

    # Sentence groups (a word ending in . ! ? closes a sentence), used by the VADER fallback to give
    # words with no charge of their own the reading of the sentence they sit in.
    sentence_of = {}
    group = []
    for i, w in enumerate(words):
        group.append(i)
        if w["word"].rstrip().endswith((".", "!", "?")):
            for j in group:
                sentence_of[j] = list(group)
            group = []
    for j in group:
        sentence_of[j] = list(group)
    sentence_score = {}

    def sentence_compound(i):
        key = tuple(sentence_of[i])
        if key not in sentence_score:
            text = " ".join(words[j]["word"] for j in key)
            sentence_score[key] = _get_vader().polarity_scores(text)["compound"]
        return sentence_score[key]

    rows = []
    for i, w in enumerate(words):
        if lexicon:
            va = _word_va_nrc(w["word"], lexicon)
            confidence = 1.0
            if va is None:  # word not in the lexicon: neutral, flagged as no-opinion
                va, confidence = (0.0, 0.0), 0.0
        else:
            va = _word_va_vader(w["word"])
            confidence = 1.0
            if va is None:  # no charge of its own: take the sentence's reading (handles negation too)
                c = sentence_compound(i)
                va = (c, abs(c))
                confidence = 0.5 if c != 0.0 else 0.0
        end_s = words[i + 1]["start"] if i + 1 < len(words) else w["end"]
        rows.append({
            "start_s": w["start"], "end_s": max(end_s, w["end"]),
            "v": va[0], "a": va[1], "label": w["word"], "confidence": confidence,
        })

    if rows:
        print(f"Text-emotion: {len(rows)} words via {backend} "
              f"({'NRC VAD lexicon' if backend == 'nrc_vad' else 'VADER fallback - no NRC lexicon file configured'})")
    return rows
