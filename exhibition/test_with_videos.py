"""TEST ONLY: run the exhibition exactly as a visitor would use it, but fed by two videos instead of the camera
and microphone.

  Phase 1 (training): the first video plays as the "camera" and its sound as the "microphone". Start teaching is
                      pressed like a visitor would: each take stops by itself after max_record_seconds, then the
                      next take starts a couple of seconds later, until the video ends.
  Phase 2 (playing):  the second video plays the same way, in listening mode only (nothing is taught), so you see
                      the face it learned working from the voice alone. "Your face" shows the actor's own face.
                      It loops until you close the window (Ctrl+Q).

The sound is played through your speakers so you can hear what the face reacts to. Nothing in exhibit_app.py or the
main tool is changed: this script only swaps the camera and microphone for the videos while it runs. It keeps its
lessons in exhibition/test_run/ and records no visitor files, so your real exhibition lessons and recordings are
untouched.

Training happens once: if exhibition/test_run/ already has lessons from an earlier run, it skips straight to
phase 2. To train again from blank, delete the test_run folder, or run it with --retrain.

Run: python exhibition/test_with_videos.py [--retrain] [--credit "Performer credit"] train.mp4 play.mp4
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

GAP_BETWEEN_TAKES = 2.0     # seconds between one "visitor" take and the next
FIRST_TAKE_AFTER = 3.0      # seconds after the video starts before the first take
FRAME_WIDTH = 640           # the video is shrunk to about webcam size (a small copy is made once and played)

SOURCE = {"video": None, "audio": None, "t0": None, "duration": 0.0, "name": ""}


def _load_audio(video_path):
    """The video's sound, mono, at the sample rate the live session uses (from the .wav next to it if there is
    one, otherwise extracted with ffmpeg)."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from facepipeline.config import SAMPLE_RATE
    wav = video_path.with_suffix(".wav")
    if not wav.exists():
        import subprocess
        wav = HERE / "test_run" / (video_path.stem + ".wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-ac", "1",
                        "-ar", str(SAMPLE_RATE), str(wav)], check=True)
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd
        g = gcd(int(sr), int(SAMPLE_RATE))
        x = resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return x, SAMPLE_RATE


def _small_copy(video_path):
    """A small (640 px wide, no sound) copy of the video, made once and kept in test_run/: decoding full HD 30
    times a second was the heavy part. Made with ffmpeg if it is installed, otherwise with OpenCV (slower)."""
    import shutil
    import subprocess
    video_path = Path(video_path)
    out = HERE / "test_run" / f"{video_path.stem}_small.mp4"
    if out.exists() and out.stat().st_mtime >= video_path.stat().st_mtime and out.stat().st_size > 0:
        return out
    print(f"Making a small copy of {video_path.name} (once; it's kept for next time)...")
    tmp = out.with_suffix(".part.mp4")
    if shutil.which("ffmpeg"):
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-an",
                            "-vf", f"scale={FRAME_WIDTH}:-2", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", str(tmp)], check=True)
            tmp.replace(out)
            return out
        except Exception as e:
            print(f"  ffmpeg failed ({e}); using OpenCV instead")
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    writer, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        writer.write(frame)
        n += 1
        if n % 900 == 0:
            print(f"  {100 * n // total}%")
    cap.release()
    if writer is None:
        return video_path
    writer.release()
    tmp.replace(out)
    return out


def _use(video_path):
    SOURCE["video"] = _small_copy(video_path)
    SOURCE["audio"] = _load_audio(Path(video_path))
    SOURCE["duration"] = len(SOURCE["audio"][0]) / SOURCE["audio"][1]
    SOURCE["name"] = Path(video_path).stem
    SOURCE["t0"] = None


# ---------------------------------------------------------------- the "microphone": the video's sound
class VideoSoundInput:
    """Stands in for sounddevice.InputStream: hands the live session the video's sound in 20 ms blocks at real
    speed (and plays it on the speakers); after the end it keeps handing over silence."""

    def __init__(self, samplerate=None, channels=1, device=None, blocksize=None, callback=None, **kw):
        self.callback = callback
        self.block = int(blocksize or 320)
        self._stop = threading.Event()

    def start(self):
        x, sr = SOURCE["audio"]
        try:
            import sounddevice as real_sd
            real_sd.play(x, sr)
        except Exception as e:
            print(f"[test] could not play the sound on the speakers: {e}")
        SOURCE["t0"] = time.perf_counter()
        threading.Thread(target=self._feed, args=(x, sr, SOURCE["t0"]), daemon=True).start()

    def _feed(self, x, sr, t0):
        i, n = 0, self.block
        silence = np.zeros(n, np.float32)
        while not self._stop.is_set():
            due = t0 + i * n / sr
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            chunk = x[i * n:(i + 1) * n]
            if len(chunk) < n:
                chunk = silence
            self.callback(chunk.reshape(-1, 1), n, None, None)
            i += 1

    def stop(self):
        self._stop.set()
        try:
            import sounddevice as real_sd
            real_sd.stop()
        except Exception:
            pass

    def close(self):
        self.stop()


# ---------------------------------------------------------------- the "camera": the video's picture
class VideoCamera:
    """Stands in for cv2.VideoCapture: gives the video's frames at real speed, in step with the sound (frames are
    skipped if the computer falls behind, like a real camera). Returns no frame after the end."""

    def __init__(self, real_capture):
        self.cap = real_capture(str(SOURCE["video"]))
        self.fps = self.cap.get(5) or 30.0      # 5 = CAP_PROP_FPS
        self.pos = 0

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):
        return self.fps if prop == 5 else self.cap.get(prop)

    def read(self):
        import cv2
        while SOURCE["t0"] is None:             # wait until the sound starts, so both stay in step
            time.sleep(0.01)
        t0 = SOURCE["t0"]
        behind = int((time.perf_counter() - t0) * self.fps) - self.pos
        for _ in range(max(0, behind)):         # catch up by skipping frames
            if not self.cap.grab():
                return False, None
            self.pos += 1
        wait = t0 + self.pos / self.fps - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        ok, frame = self.cap.read()
        self.pos += 1
        if not ok:
            time.sleep(0.05)
            return False, None
        h, w = frame.shape[:2]
        if w > FRAME_WIDTH:
            frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
        return True, frame

    def grab(self):
        return self.cap.grab()

    def release(self):
        self.cap.release()


def _install():
    import cv2
    import sounddevice
    real_capture = cv2.VideoCapture
    cv2.VideoCapture = lambda *a, **k: VideoCamera(real_capture)
    sounddevice.InputStream = VideoSoundInput


# ---------------------------------------------------------------- the "visitor"
def main():
    ap = argparse.ArgumentParser(
        description="Run the exhibition kiosk offline using two local videos (train.mp4 and play.mp4)."
    )
    ap.add_argument("train_video", type=Path, help="video used in phase 1 (live teaching)")
    ap.add_argument("play_video", type=Path, help="video used in phase 2 (voice-only playback)")
    ap.add_argument("--retrain", action="store_true", help="ignore cached lessons in exhibition/test_run/ and retrain")
    ap.add_argument("--credit", default="", help="optional performer credit banner shown below the faces")
    args = ap.parse_args()

    TRAIN, PLAY, RETRAIN, CREDIT = args.train_video, args.play_video, args.retrain, args.credit
    for p in (TRAIN, PLAY):
        if not p.exists():
            raise SystemExit(f"Video not found: {p}")
    test_dir = HERE / "test_run"
    test_dir.mkdir(exist_ok=True)
    import exhibit_app as ea
    # the test's own lessons (no visitor recordings). Kept from an earlier run unless --retrain.
    ea.TaughtFace.store = test_dir / "face_lessons.npz"
    ea.TaughtEmotion.store = test_dir / "emotion_lessons.npz"
    marker = test_dir / "trained_on.txt"
    have = ea.TaughtFace.store.exists() and ea.TaughtEmotion.store.exists()
    same = not marker.exists() or marker.read_text(encoding="utf-8").strip() == Path(TRAIN).name
    train = RETRAIN or not have or not same
    if train:
        for f in (ea.TaughtFace.store, ea.TaughtEmotion.store, marker):
            if f.exists():
                f.unlink()
    print("Training from blank first." if train else
          "Using the lessons from the earlier training run (delete exhibition/test_run or use --retrain to train again).")
    print("Loading the sound...")
    _small_copy(PLAY)
    if train:
        _small_copy(TRAIN)
    _install()
    play_audio = (_load_audio(Path(PLAY)), Path(PLAY))
    if train:
        _use(TRAIN)
    else:
        (x_sr, path) = play_audio
        SOURCE.update(video=_small_copy(path), audio=x_sr, duration=len(x_sr[0]) / x_sr[1], name=path.stem, t0=None)

    app = ea.Exhibit()
    app.st["record_with_consent"] = False
    app._cam_code = 0                    # skip the camera search; the "camera" is the video
    # the switch button goes the other way here: back to the live exhibition
    if getattr(app, "switch_btn", None) is not None:
        app.switch_btn.configure(text="Try it yourself", command=lambda: app._launch_and_quit(HERE / "exhibit_app.py"))
    # no scrolling text to read in the test (the actor already has their lines): a small credit there instead
    app._scroll_script = lambda: None
    credit_parent = app.scroll_c.master if getattr(app, "scroll_c", None) is not None else None
    for w in (getattr(app, "script_head", None), getattr(app, "scroll_c", None)):
        if w is not None:
            w.pack_forget()
    credit_note = None
    if credit_parent is not None:
        import tkinter as tk
        if CREDIT:
            tk.Label(credit_parent, text=CREDIT, bg=ea.PANEL, fg=ea.TEXT, font=("Helvetica", 16, "bold"),
                     anchor="w").pack(fill="x", padx=24, pady=(10, 0))
        credit_note = tk.Label(credit_parent, text="", bg=ea.PANEL, fg=ea.DIM, font=("Helvetica", 14),
                               anchor="w", justify="left", wraplength=1300)
        credit_note.pack(fill="x", padx=24, pady=(4, 0))

    def note(phase):
        if credit_note is not None:
            credit_note.configure(text=(
                "Demo: the face is learning from his performance of one speech." if phase == "train" else
                "Demo: the face learned from one of his speeches, and is now performing another it has never "
                "heard - from his voice alone."))
    try:
        app.attributes("-fullscreen", False)
        app.state("zoomed")
    except Exception:
        pass
    note("train" if train else "play")
    state = {"phase": "train" if train else "play", "next_take": FIRST_TAKE_AFTER, "was": "listen", "takes": 0}

    def title(text):
        app.title(f"TEST - {text}")
        print(f"[test] {text}")

    def control():
        try:
            if app.session is None or SOURCE["t0"] is None:
                return
            t = time.perf_counter() - SOURCE["t0"]
            end = SOURCE["duration"]
            if state["phase"] == "train":
                if state["was"] == "teach" and app.mode != "teach":      # a take just ended
                    state["next_take"] = t + GAP_BETWEEN_TAKES
                state["was"] = app.mode
                if app.mode != "teach" and state["next_take"] <= t < end - 5:
                    state["takes"] += 1
                    title(f"training on {SOURCE['name'][:40]}...  take {state['takes']}  "
                          f"({int(t)} / {int(end)} s)")
                    app._teach_start()
                    state["was"] = "teach"
                if t > end + 1:
                    if app.mode == "teach":
                        app._teach_stop()
                    marker.write_text(Path(TRAIN).name, encoding="utf-8")    # training finished: reuse next time
                    title("switching to the second video...")
                    state["phase"] = "switch"
                    old = app.session
                    app.session = None
                    old.stop()
                    (x_sr, path) = play_audio
                    SOURCE.update(video=_small_copy(path), audio=x_sr, duration=len(x_sr[0]) / x_sr[1],
                                  name=path.stem, t0=None)
                    app._restart()
                    state["phase"] = "play"
                    note("play")
                    title(f"playing {SOURCE['name'][:40]}... (listening only, nothing is taught)")
            elif state["phase"] == "play" and t > end + 1:      # loop the second video
                state["loops"] = state.get("loops", 1) + 1
                old = app.session
                app.session = None
                old.stop()
                SOURCE["t0"] = None
                app._restart()
                title(f"playing {SOURCE['name'][:40]}... (listening only, nothing is taught)  "
                      f"- loop {state['loops']}  (Ctrl+Q to quit)")
        finally:
            app.after(200, control)

    title(f"training on {SOURCE['name'][:40]}..." if train else
          f"playing {SOURCE['name'][:40]}... (listening only, nothing is taught)")
    app.after(1000, control)
    app.mainloop()


if __name__ == "__main__":
    main()
