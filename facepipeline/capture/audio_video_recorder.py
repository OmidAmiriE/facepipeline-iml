"""
Enrollment recording: captures webcam video and microphone audio together.

Moved verbatim (behavior-preserving) from the original record_enrollment.py,
minus the SER/auto-mapping and CLI parts, which now live in
facepipeline.emotion.speech_emotion and scripts/record_enrollment.py
respectively.
"""

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd
import soundfile as sf

from ..config import SAMPLE_RATE


class AudioLevel:
    """Thread-safe holder for the latest input RMS, so the video loop can draw a live meter."""

    def __init__(self):
        self._lock = threading.Lock()
        self._rms = 0.0

    def set(self, value: float):
        with self._lock:
            self._rms = value

    def get(self) -> float:
        with self._lock:
            return self._rms


def record_audio(out_path: Path, stop_event: threading.Event, device=None, level: AudioLevel = None):
    """Records mic audio in a background thread until stop_event is set."""
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio] stream status: {status}")
        if level is not None:
            level.set(float(np.sqrt(np.mean(indata.astype(np.float64) ** 2))))
        q.put(indata.copy())

    try:
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, device=device, callback=callback)
    except Exception as e:
        print(f"[audio] Could not open input stream: {e}")
        print("Run with --list-devices to see valid device indices, then pass --device N.")
        sf.write(str(out_path), np.zeros((0, 1)), SAMPLE_RATE)
        return

    with stream:
        chunks = []
        while not stop_event.is_set():
            try:
                chunks.append(q.get(timeout=0.1))
            except queue.Empty:
                continue
    audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1))
    sf.write(str(out_path), audio, SAMPLE_RATE)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
    print(f"Saved audio -> {out_path}  ({len(audio)/SAMPLE_RATE:.1f}s, peak={peak:.4f}, rms={rms:.4f})")
    if peak < 0.001:
        print("[audio] WARNING: recorded audio is effectively silent. Likely causes:")
        print("  1. Wrong input device was used - run with --list-devices and pick the right one with --device N")
        print("  2. Mic permission not granted to your terminal/IDE (common on macOS: System Settings ->")
        print("     Privacy & Security -> Microphone -> enable it for Terminal/PyCharm/VS Code)")
        print("  3. Mic is muted or input gain is at 0 in your OS sound settings")


def record_video(out_path: Path, stop_event: threading.Event, camera_index: int = 0,
                  max_seconds: float = 600, level: AudioLevel = None,
                  hsemotion_model: str = "enet_b0_8_best_afew"):
    """
    Captures webcam frames until a key is pressed, stop_event is set, or
    max_seconds elapses.

    Keys:
      's' - stop and save (what 'q' used to do)
      'q' - stop and DISCARD - the caller (run_enrollment_take) deletes the
            recorded video/audio files and skips every automatic pass when
            this returns True
      'r' - toggle a live on-screen overlay: a real-time face-emotion guess
            (the same HSEmotion model the enrollment face-emotion pass uses)
            plus a real-time "FACS proxy" (MediaPipe blendshapes - NOT
            OpenFace's actual Action Units, which can only be computed
            offline from the saved video - see capture.live_overlay's
            docstring for why)
      timeout (max_seconds elapsed without a key) - saves, same as 's'

    Returns True if the take was discarded ('q'), False otherwise.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    overlay = None
    overlay_on = False
    discarded = False

    start = time.time()
    while not stop_event.is_set() and (time.time() - start) < max_seconds:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)  # always write the raw frame - overlay drawing below never touches the saved file

        if overlay_on:
            if overlay is None:
                from .live_overlay import LiveOverlay
                overlay = LiveOverlay(hsemotion_model=hsemotion_model)
            overlay.update(frame)
            overlay.draw(frame)

        cv2.putText(frame, "[s] save & stop   [q] discard & stop   [r] toggle live overlay", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        if level is not None:
            # Live mic level bar - if this never moves while you talk, the mic input is the problem.
            bar_x, bar_y, bar_w, bar_h = 20, height - 40, 200, 18
            rms = level.get()
            fill = int(min(1.0, rms * 12) * bar_w)  # rough scaling for a visible bar at normal speech volume
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 0), -1)
            cv2.putText(frame, "mic level", (bar_x, bar_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow("Enrollment capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            break
        elif key == ord("q"):
            discarded = True
            break
        elif key == ord("r"):
            overlay_on = not overlay_on
            print(f"[capture] live overlay {'on' if overlay_on else 'off'}")

    stop_event.set()  # tell the audio thread to stop too
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    if discarded:
        print(f"Discarded take (pressed 'q') - {out_path} will be deleted, not processed")
    else:
        print(f"Saved video -> {out_path}")
    return discarded
