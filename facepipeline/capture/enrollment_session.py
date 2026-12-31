"""
run_enrollment_take(): the full "record one enrollment clip" flow - webcam +
mic recording, then every automatic pass that runs on the result (SER,
OpenFace AUs, openSMILE audio features, Whisper transcription/alignment,
text-emotion, face-emotion).

reprocess_take(): re-runs just the automatic passes on an *already recorded*
take - no camera/mic involved - so changing a Settings value (a different
Whisper size, a new OpenFace path, a different window/hop, toggling a
skip flag) can be applied without re-recording. The panel's "Re-run
extraction..." button calls this.

Both share _process_take(), which is the single place the actual pass
logic lives, so the two entry points can't drift apart.

This is the single place that logic lives. Both scripts/record_enrollment.py
(CLI) and the panel's "Record new take"/"Re-run extraction..." buttons call
into here, so recording/processing behavior can't drift between entry
points the way it would if each re-implemented it.
"""

import os
import threading
from pathlib import Path

from ..audio_features.opensmile_features import extract_features as extract_audio_features
from ..config import DEFAULT_WHISPER_MODEL, load_settings
from ..emotion import face_emotion, text_emotion
from ..emotion.speech_emotion import analyze_windows
from ..facial_au.blendshape_extraction import extract_blendshape_curves
from ..facial_au.openface_extraction import extract_facs_curve
from ..io import (
    save_audio_features_csv,
    save_emotion_curve_csv,
    save_facs_csv,
    save_project_file,
    save_transcript_json,
    save_va_curve_csv,
)
from ..speech_to_text.whisper_transcribe import transcribe_or_align
from .audio_video_recorder import AudioLevel, record_audio, record_video
from .video_timing import retime_video_to_audio


def _process_take(video_path, audio_path, out_dir, out_name,
                   skip_ser=False, window=2.0, hop=0.5,
                   reference_text=None, whisper_model=DEFAULT_WHISPER_MODEL,
                   skip_facs=False, openface_exe=None,
                   skip_audio_features=False,
                   skip_text_emotion=False, nrc_vad_lexicon_path=None,
                   skip_face_emotion=False, hsemotion_model="enet_b0_8_best_afew",
                   face_sample_fps=5.0,
                   transcript=None, on_status=None):
    """
    Runs every automatic pass on an already-recorded video/audio pair and
    writes/updates that take's .faceanim manifest. Shared by
    run_enrollment_take() (called right after recording) and
    reprocess_take() (called on a take that's already on disk).

    transcript: if given, re-uses this instead of re-running Whisper - the
    panel's "Re-run extraction..." passes its currently-loaded transcript
    here so re-running the numeric passes doesn't also silently discard a
    hand-corrected transcript (there's a separate "Re-align to audio"
    button for deliberately re-transcribing/re-aligning).

    See run_enrollment_take()'s docstring for what each skip_*/path
    argument controls - identical here.

    Returns the same result dict shape run_enrollment_take() returns.
    """
    def status(msg):
        print(msg)
        if on_status:
            on_status(msg)

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    curve_path = out_dir / f"{out_name}_emotion_curve.csv"
    transcript_path = out_dir / f"{out_name}_transcript.json"
    facs_path = out_dir / f"{out_name}_facs.csv"
    blendshapes_path = out_dir / f"{out_name}_blendshapes.csv"
    audio_features_path = out_dir / f"{out_name}_audio_features.csv"
    text_emotion_path = out_dir / f"{out_name}_text_emotion.csv"
    face_emotion_path = out_dir / f"{out_name}_face_emotion.csv"
    project_path = out_dir / f"{out_name}.faceanim"

    result = {"discarded": False, "video": video_path, "audio": audio_path, "emotion_csv": None,
              "facs_csv": None, "blendshapes_csv": None, "audio_features_csv": None,
              "text_emotion_csv": None, "face_emotion_csv": None,
              "transcript_json": None, "transcript": None, "project_file": None}

    # The passes fall into two independent groups that run side by side (two threads; the heavy work
    # happens in native code - PyTorch, MediaPipe, openSMILE - so they really do run at the same time):
    #   sound:   speech emotion, voice features, then transcript -> word emotion (those two in order)
    #   picture: face tracking (blendshapes or OpenFace), face emotion
    face_target = load_settings().get("face_target", "blendshapes")
    transcribe = bool(load_settings().get("transcribe", True))
    stage = {"sound": "", "picture": ""}
    stage_lock = threading.Lock()

    def gstatus(group, msg):
        with stage_lock:
            if msg.startswith("[warn]"):
                status(msg)
                return
            stage[group] = msg
            status("   |   ".join(m for m in stage.values() if m))

    def sound_group():
        nonlocal transcript, skip_text_emotion
        st = lambda m: gstatus("sound", m)
        if not skip_ser:
            st("Speech emotion...")
            rows = analyze_windows(audio_path, window_seconds=window, hop_seconds=hop)
            save_emotion_curve_csv(curve_path, rows)
            result["emotion_csv"] = curve_path

        if not skip_audio_features:
            st("Voice features (openSMILE)...")
            try:
                rows, feature_names = extract_audio_features(audio_path, window_seconds=window, hop_seconds=hop)
                save_audio_features_csv(audio_features_path, rows, feature_names)
                result["audio_features_csv"] = audio_features_path
            except Exception as e:
                st(f"[warn] openSMILE audio-feature extraction skipped: {e}")

        if transcript is None and not transcribe:
            st("Transcription is off (no transcript or word emotion)")
            skip_text_emotion = True
        else:
            if transcript is None:
                st("Aligning script to audio..." if reference_text else "Transcribing...")
                transcript = transcribe_or_align(audio_path, reference_text=reference_text, model_size=whisper_model)
            else:
                st("Reusing the loaded transcript...")
            save_transcript_json(transcript_path, transcript)
            result["transcript_json"] = transcript_path
            result["transcript"] = transcript

            if transcript.get("mode") == "alignment" and transcript.get("match_ratio", 1.0) < 0.8:
                st(f"[warn] script/audio match is only {transcript['match_ratio']:.0%} - "
                   f"the take may have deviated from the script; check the alignment.")

        if not skip_text_emotion:
            st("Word emotion...")
            try:
                # Per-word (see text_emotion.analyze_words' docstring), not on the window/hop grid -
                # a word has its own real start/end.
                rows = text_emotion.analyze_words(transcript, nrc_vad_lexicon_path=nrc_vad_lexicon_path)
                if rows:
                    save_va_curve_csv(text_emotion_path, rows)
                    result["text_emotion_csv"] = text_emotion_path
                else:
                    st("[warn] text-emotion: no scoreable words in transcript")
            except Exception as e:
                st(f"[warn] text-emotion guess skipped: {e}")
        st("Sound passes done")

    def picture_group():
        st = lambda m: gstatus("picture", m)
        if face_target == "blendshapes" and not skip_facs:
            st("Face tracking (MediaPipe)...")
            try:
                names, curves = extract_blendshape_curves(video_path)
                save_facs_csv(blendshapes_path, names, curves)
                result["blendshapes_csv"] = blendshapes_path
            except Exception as e:
                st(f"[warn] blendshape extraction skipped: {e}")

        # OpenFace's Action Units: the face target when "action_units" is chosen; otherwise, next to the
        # blendshapes, for the FACS emotion guess and the AU view in Compare models (when OpenFace is installed)
        want_aus = not skip_facs if face_target == "action_units" else (
            not load_settings().get("skip_facs_emotion", False) and bool(openface_exe) and os.path.exists(str(openface_exe)))
        if want_aus and video_path:
            st("Action Units (OpenFace)...")
            try:
                au_names, curves = extract_facs_curve(video_path, out_dir=out_dir, exe_path=openface_exe)
                save_facs_csv(facs_path, au_names, curves)
                result["facs_csv"] = facs_path
            except Exception as e:
                st(f"[warn] OpenFace extraction skipped: {e}")

        if not skip_face_emotion:
            st("Face emotion (HSEmotion)...")
            try:
                rows = face_emotion.analyze_windows(video_path, window_seconds=window, hop_seconds=hop,
                                                     sample_fps=face_sample_fps, model_name=hsemotion_model)
                if rows:
                    save_va_curve_csv(face_emotion_path, rows)
                    result["face_emotion_csv"] = face_emotion_path
                else:
                    st("[warn] face-emotion: no face detected in any sampled frame")
            except Exception as e:
                st(f"[warn] face-emotion extraction skipped: {e}")
        st("Picture passes done")

    try:  # import the heavy libraries once here, before two threads both try to import them first
        import torch  # noqa: F401
    except Exception:
        pass
    errors = {}

    def run(name, fn):
        try:
            fn()
        except Exception as e:  # raised again below, once the other group has finished too
            errors[name] = e

    threads = [threading.Thread(target=run, args=("sound", sound_group), daemon=True)]
    if video_path:
        threads.append(threading.Thread(target=run, args=("picture", picture_group), daemon=True))
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise next(iter(errors.values()))

    save_project_file(
        project_path,
        video=result["video"], audio=result["audio"],
        emotion_csv=result["emotion_csv"], facs_csv=result["facs_csv"],
        blendshapes_csv=result["blendshapes_csv"],
        audio_features_csv=result["audio_features_csv"],
        text_emotion_csv=result["text_emotion_csv"], face_emotion_csv=result["face_emotion_csv"],
        transcript_json=result["transcript_json"],
    )
    result["project_file"] = project_path

    status("Done.")
    return result


def run_enrollment_take(out_name, out_dir="recordings", camera_index=0, device=None, seconds=600,
                         skip_ser=False, window=2.0, hop=0.5,
                         reference_text=None, whisper_model=DEFAULT_WHISPER_MODEL,
                         skip_facs=False, openface_exe=None,
                         skip_audio_features=False,
                         skip_text_emotion=False, nrc_vad_lexicon_path=None,
                         skip_face_emotion=False, hsemotion_model="enet_b0_8_best_afew",
                         face_sample_fps=5.0,
                         on_status=None):
    """
    Records one enrollment take and runs every automatic pass on it. Blocks
    until the recording is stopped (via 'q' in the video window, or
    `seconds` elapsing).

    reference_text: if given, "alignment mode" - see
    facepipeline.speech_to_text.whisper_transcribe.transcribe_or_align.

    Recording controls (see capture.audio_video_recorder.record_video):
    's' stops and saves the take; 'q' stops and DISCARDS it instead - the
    video/audio files are deleted and every automatic pass below is skipped,
    returning {"discarded": True, "video": None, ...all other keys None}.
    'r' toggles a live on-screen overlay (real-time face-emotion + a live
    "FACS proxy" - see capture.live_overlay). Letting max_seconds elapse
    without pressing a key saves, same as 's'.

    skip_facs / openface_exe: control the OpenFace Action Unit extraction
    pass (facepipeline.facial_au.openface_extraction) that runs on the
    recorded video afterward. Failures here (e.g. OpenFace not installed on
    this machine) are caught and reported via status(), not raised - a
    missing FACS curve shouldn't fail the whole take when the video/audio/
    transcript already recorded fine.

    skip_audio_features: controls the openSMILE eGeMAPS pass
    (facepipeline.audio_features.opensmile_features) that runs on the
    recorded audio, using the same window/hop as the SER pass so the two
    line up in time. Same defensive try/except as OpenFace.

    skip_text_emotion / nrc_vad_lexicon_path: controls the text-emotion pass
    (facepipeline.emotion.text_emotion) over the transcript's word
    timestamps - runs after transcription since it needs the transcript.
    Uses the NRC VAD Lexicon if nrc_vad_lexicon_path points at a real file,
    otherwise falls back to VADER automatically (see that module's
    docstring for why). Same defensive try/except as OpenFace.

    skip_face_emotion / hsemotion_model / face_sample_fps: controls the
    independent face-emotion pass (facepipeline.emotion.face_emotion,
    HSEmotion) over the recorded video - enrollment's third circumplex
    marker alongside voice and text. Same defensive try/except as OpenFace.

    on_status: optional callable(str) for progress messages (e.g. wiring
    this to a GUI status label). Always also printed to stdout.

    Also writes a "<out_name>.faceanim" project manifest into out_dir once
    everything else is done - a single file pointing at every output this
    take produced, which the panel's "Open project..." browse button reads
    instead of needing --video/--audio/--emotion-csv/... spelled out
    individually. See facepipeline.io.save_project_file/load_project_file.

    Returns, if saved, {"discarded": False, "video": Path, "audio": Path,
    "emotion_csv": Path or None, "facs_csv": Path or None,
    "audio_features_csv": Path or None, "text_emotion_csv": Path or None,
    "face_emotion_csv": Path or None, "transcript_json": Path,
    "transcript": dict, "project_file": Path}. If discarded (see above),
    {"discarded": True, "video": None, ...every other key None}.
    """
    def status(msg):
        print(msg)
        if on_status:
            on_status(msg)

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    video_path = out_dir / f"{out_name}.mp4"
    audio_path = out_dir / f"{out_name}.wav"

    status("Recording - [s] save & stop, [q] discard & stop, [r] toggle live overlay...")
    level = AudioLevel()
    stop_event = threading.Event()
    audio_thread = threading.Thread(
        target=record_audio, args=(audio_path, stop_event), kwargs={"device": device, "level": level}
    )
    audio_thread.start()

    discarded = record_video(video_path, stop_event, camera_index=camera_index, max_seconds=seconds,
                              level=level, hsemotion_model=hsemotion_model)

    audio_thread.join()

    if discarded:
        status("Take discarded - deleting recorded files, skipping analysis.")
        for p in (video_path, audio_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError as e:
                status(f"[warn] could not delete {p}: {e}")
        return {"discarded": True, "video": None, "audio": None, "emotion_csv": None,
                "facs_csv": None, "audio_features_csv": None,
                "text_emotion_csv": None, "face_emotion_csv": None,
                "transcript_json": None, "transcript": None, "project_file": None}

    # The webcam usually delivers fewer frames per second than the nominal fps the video file is
    # written with, so the file plays too fast against the (real-time) audio. Stretch it to match
    # before any analysis, so every time stamp from the video lines up with the audio.
    try:
        retimed = retime_video_to_audio(video_path, audio_path)
        if retimed:
            status(f"Video timing corrected: {retimed[0]:.1f}s -> {retimed[1]:.1f}s to match the audio.")
    except Exception as e:
        status(f"[warn] could not correct video timing (is ffmpeg on PATH?): {e}")

    result = _process_take(
        video_path, audio_path, out_dir, out_name,
        skip_ser=skip_ser, window=window, hop=hop,
        reference_text=reference_text, whisper_model=whisper_model,
        skip_facs=skip_facs, openface_exe=openface_exe,
        skip_audio_features=skip_audio_features,
        skip_text_emotion=skip_text_emotion, nrc_vad_lexicon_path=nrc_vad_lexicon_path,
        skip_face_emotion=skip_face_emotion, hsemotion_model=hsemotion_model,
        face_sample_fps=face_sample_fps,
        on_status=on_status,
    )
    return result


def reprocess_take(video_path, audio_path=None, out_dir=None, out_name=None, transcript=None, **kwargs):
    """
    Re-runs every automatic pass on an already-recorded take - no camera/mic
    involved - so a changed Settings value (Whisper size, OpenFace path,
    window/hop, a toggled skip flag, ...) can be applied without
    re-recording. This is what the panel's "Re-run extraction..." button
    calls.

    video_path is required; audio_path/out_dir/out_name default to the
    obvious siblings (same stem, same folder) if not given. transcript: pass
    the currently-loaded transcript to reuse it instead of re-running
    Whisper (the usual case - re-transcribing is "Re-align to audio"'s job,
    not this button's). Every other keyword argument is identical to
    run_enrollment_take()'s (skip_ser, window, hop, whisper_model,
    skip_facs, openface_exe, skip_audio_features, skip_text_emotion,
    nrc_vad_lexicon_path, skip_face_emotion, hsemotion_model,
    face_sample_fps, on_status).

    Returns the same result dict shape run_enrollment_take() returns.
    """
    if video_path is None:
        # Audio-only take: just a sound file, no video. Face passes (blendshapes/AUs, face emotion) are
        # skipped; everything that works from the audio alone (speech emotion, voice features,
        # transcript, text emotion) runs.
        if not audio_path:
            raise ValueError("an audio-only take needs audio_path")
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"No audio at {audio_path}")
        kwargs["skip_facs"] = True
        kwargs["skip_face_emotion"] = True
        return _process_take(None, audio_path, Path(out_dir) if out_dir else audio_path.parent,
                             out_name or audio_path.stem, transcript=transcript, **kwargs)

    video_path = Path(video_path)
    audio_path = Path(audio_path) if audio_path else video_path.with_suffix(".wav")
    out_dir = Path(out_dir) if out_dir else video_path.parent
    out_name = out_name or video_path.stem

    if not video_path.exists():
        raise FileNotFoundError(f"No video at {video_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"No audio at {audio_path}")

    return _process_take(video_path, audio_path, out_dir, out_name, transcript=transcript, **kwargs)
