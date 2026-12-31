"""
Live mode: the trained model running on your voice as you speak (and, optionally, the camera alongside).

Audio comes in continuously. Every hop (e.g. 0.25 s) the latest window of sound (e.g. 0.5 s) goes through the
same steps as an offline take:
    voice features (openSMILE eGeMAPS)  +  voice-emotion guess (SpeechBrain, on its own worker thread)
        -> emotion model -> emotion (valence, arousal)
        -> face model     -> face values (blendshapes + head)
The text-emotion input is left at (0, 0) = "no text information": transcribing words takes too long to keep up.
Rhubarb is not used either (it needs a whole file).

The camera (optional) is read on its own thread: MediaPipe gives the real face values and head pose for each
frame, HSEmotion a face-emotion guess a few times a second - so the model's face can be compared with your
real face as you speak.

The session can also record what it hears and sees (a .wav and an .mp4), to open afterwards as a normal take.

Nothing here touches Tk: the panel polls the latest results (all reads/writes go through one lock).
"""

import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..config import DEFAULT_MEDIAPIPE_MODEL_PATH, HEAD_NAMES, HEAD_RANGE_DEG, SAMPLE_RATE
from ..emotion.speech_emotion import VA_MAP


class LiveSession:
    def __init__(self, model, window_s, hop_s, audio_device=None, camera_index=None, record_base=None,
                 hsemotion_model="enet_b0_8_best_afew", face_sample_fps=5.0,
                 mediapipe_model=DEFAULT_MEDIAPIPE_MODEL_PATH):
        """model: the loaded PersonalizedKNN (with its emotion_model). camera_index None = no camera.
        record_base: path without extension (e.g. recordings/live_01) to save .wav/.mp4, or None."""
        self.model = model
        self.window_s, self.hop_s = float(window_s), float(hop_s)
        self.audio_device = audio_device
        self.camera_index = camera_index
        self.record_base = Path(record_base) if record_base else None
        self.hsemotion_model = hsemotion_model
        self.face_sample_fps = float(face_sample_fps)
        self.mediapipe_model = mediapipe_model

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []
        self.error = None            # first error from any thread (shown by the panel)
        self.t0 = None               # wall-clock start (time.perf_counter)

        # audio
        try:
            from ..config import load_settings
            self.ser_context_s = max(self.window_s, float(load_settings().get("ser_context_seconds") or 0))
        except Exception:
            self.ser_context_s = self.window_s
        keep = int((max(self.window_s, self.ser_context_s) + 1.0) * SAMPLE_RATE)
        self._audio = np.zeros(keep, np.float32)   # ring of the latest samples
        self._audio_n = 0                          # samples received so far
        self._wav_q = queue.Queue() if self.record_base else None
        self.level = 0.0

        # voice emotion worker (latest window only)
        self._ser_req = None
        self._ser_event = threading.Event()
        self.voice_va = (0.0, -0.05)               # neutral until the first guess
        self.voice_label = "neu"
        self.ser_error = None

        # model output: the last two predictions, for smooth output in between
        n_smooth = max(1, int(getattr(model, "smooth_windows", 1) or 1))
        self._e_hist = deque(maxlen=max(1, int(getattr(getattr(model, "emotion_model", None), "smooth_windows", 1) or 1)))
        self._f_hist = deque(maxlen=n_smooth)
        self._pred_prev = None                     # (time, values array)
        self._pred_cur = None
        self.emotion = None                        # (v, a) from the emotion model
        self.face_names = list(model.face_names)
        self._x_hist = deque(maxlen=int(getattr(model, "context", 0) or 0) + 1)
        self.windows_done = 0
        self.last_proc_ms = 0.0

        # camera
        self.cam_frame = None                      # latest BGR frame (for display)
        self.cam_values = None                     # latest {name: value} incl. head 0..1
        self.cam_rest = None                       # the first face's blendshapes (resting face)
        self.face_va = None                        # latest HSEmotion (v, a)
        self.face_label = None
        self.cam_fps = 0.0
        self.video_path = None
        self.wav_path = None

    # ------------------------------------------------------------------ control
    def start(self):
        import sounddevice as sd
        from ..audio_features.opensmile_features import _get_smile
        _get_smile()  # load before the clock starts
        self.t0 = time.perf_counter()

        def callback(indata, frames, time_info, status):
            x = indata[:, 0].astype(np.float32) if indata.ndim > 1 else indata.astype(np.float32)
            with self._lock:
                n = len(x)
                if n >= len(self._audio):
                    self._audio[:] = x[-len(self._audio):]
                else:
                    self._audio = np.roll(self._audio, -n)
                    self._audio[-n:] = x
                self._audio_n += n
                self.level = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
            if self._wav_q is not None:
                self._wav_q.put(x.copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, device=self.audio_device,
                                      blocksize=int(SAMPLE_RATE * 0.02), callback=callback)
        self._stream.start()
        self._spawn(self._process_loop)
        self._spawn(self._ser_loop)
        if self.record_base is not None:
            self.record_base.parent.mkdir(parents=True, exist_ok=True)
            self.wav_path = str(self.record_base.with_suffix(".wav"))
            self._spawn(self._wav_writer)
        if self.camera_index is not None:
            self._spawn(self._camera_loop)

    def stop(self):
        self._stop.set()
        self._ser_event.set()
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
        for t in self._threads:
            t.join(timeout=5)
        return self.video_path, self.wav_path

    def elapsed(self):
        return time.perf_counter() - self.t0 if self.t0 else 0.0

    def _spawn(self, fn):
        def run():
            try:
                fn()
            except Exception as e:  # keep the first error for the panel; stop everything
                if self.error is None:
                    self.error = f"{fn.__name__.strip('_')}: {e}"
                self._stop.set()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self._threads.append(t)

    # ------------------------------------------------------------------ audio -> model
    def _latest_audio(self, seconds):
        with self._lock:
            n = min(int(seconds * SAMPLE_RATE), self._audio_n, len(self._audio))
            return self._audio[-n:].copy() if n > 0 else np.zeros(0, np.float32), self._audio_n

    def _features(self, chunk, pre_roll):
        """Mean of the eGeMAPS frames that fall in the last window of chunk (the pre-roll before it only gives
        the frame filters their context, like in a whole-file pass)."""
        from ..audio_features.opensmile_features import _get_smile
        df = _get_smile().process_signal(chunk, SAMPLE_RATE)
        starts = df.index.get_level_values("start").total_seconds().to_numpy()
        ends = df.index.get_level_values("end").total_seconds().to_numpy()
        mid = (starts + ends) / 2.0
        mask = mid >= pre_roll
        vals = df.to_numpy()[mask] if mask.any() else df.to_numpy()
        feats = dict(zip(df.columns, vals.mean(axis=0)))
        return np.array([feats[n] for n in self.model.audio_names], dtype=float)

    def _process_loop(self):
        pre_roll = 0.2
        next_t = self.window_s
        while not self._stop.is_set():
            # wait until a full window beyond next_t has arrived
            with self._lock:
                have = self._audio_n / SAMPLE_RATE
            if have < next_t:
                time.sleep(0.005)
                continue
            if have - next_t > 1.0:  # fell behind (slow machine): skip ahead rather than lag further
                next_t = have
            t_proc = time.perf_counter()
            chunk, _n = self._latest_audio(self.window_s + pre_roll)
            # ask the voice-emotion worker for the latest stretch of sound (it takes the latest request only);
            # live it can only hear the past, so it gets the last ser_context_s seconds, not a centred stretch
            ser_win, _n = self._latest_audio(self.ser_context_s)
            with self._lock:
                self._ser_req = ser_win
            self._ser_event.set()
            x = self._features(chunk, pre_roll=max(0.0, len(chunk) / SAMPLE_RATE - self.window_s))
            # time context, as the model was trained with: this window plus the earlier ones (looking back only)
            from ..models.personalized_knn import expand_context
            k = int(getattr(self.model, "context", 0) or 0)
            self._x_hist.append(x)
            X = expand_context(np.array(self._x_hist), k)[-1:] if k else x[None, :]
            with self._lock:
                S = np.array([self.voice_va], dtype=float)
            em = getattr(self.model, "emotion_model", None)
            if em is not None:
                e = em.predict(X, S, np.zeros_like(S))[0]
            else:
                e = S[0]
            self._e_hist.append(e)
            e = np.mean(self._e_hist, axis=0)
            y = self.model.predict(X, e[None, :])[0]
            self._f_hist.append(y)
            y = np.mean(self._f_hist, axis=0)
            t_mid = next_t - self.window_s / 2  # the moment this window stands for
            with self._lock:
                self.emotion = (float(e[0]), float(e[1]))
                self._pred_prev, self._pred_cur = self._pred_cur, (t_mid, y)
                self.windows_done += 1
                self.last_proc_ms = (time.perf_counter() - t_proc) * 1000
            next_t += self.hop_s

    def _ser_loop(self):
        try:
            from ..emotion.speech_emotion import _get_classifier
            import torch
            clf = _get_classifier()
        except Exception as e:  # no voice-emotion guess: carry on with neutral rather than stop
            self.ser_error = str(e)
            print(f"[live] voice emotion unavailable, using neutral: {e}")
            return
        while not self._stop.is_set():
            self._ser_event.wait(0.2)
            self._ser_event.clear()
            with self._lock:
                win, self._ser_req = self._ser_req, None
            if win is None or len(win) == 0:
                continue
            if float(np.sqrt(np.mean(win.astype(np.float64) ** 2))) < 1e-4:
                label = "neu"
            else:
                batch = torch.from_numpy(np.asarray(win, dtype=np.float32)).unsqueeze(0)
                _p, _s, _i, lab = clf.classify_batch(batch)
                label = str(lab[0]).strip().lower()
            with self._lock:
                self.voice_label = label
                self.voice_va = VA_MAP.get(label, (0.0, 0.0))

    def face_values(self):
        """The model's face now, as {name: value}: blended between the last two predictions so it moves
        smoothly (this adds one hop of delay). None before the first prediction."""
        with self._lock:
            prev, cur = self._pred_prev, self._pred_cur
            now = self.elapsed()
        if cur is None:
            return None
        if prev is None:
            y = cur[1]
        else:
            # play predictions back one hop late, so there is always a next one to blend towards
            a = (now - self.window_s / 2 - self.hop_s - prev[0]) / max(cur[0] - prev[0], 1e-6)
            a = min(max(a, 0.0), 1.0)
            y = prev[1] * (1 - a) + cur[1] * a
        return dict(zip(self.face_names, (float(v) for v in y)))

    def _wav_writer(self):
        import soundfile as sf
        with sf.SoundFile(self.wav_path, "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16") as f:
            while not (self._stop.is_set() and self._wav_q.empty()):
                try:
                    f.write(self._wav_q.get(timeout=0.1))
                except queue.Empty:
                    continue

    # ------------------------------------------------------------------ camera
    def _camera_loop(self):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        from ..facial_au.blendshape_extraction import _euler_degrees

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera {self.camera_index}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps < 5 or fps > 120:
            fps = 30.0
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.mediapipe_model)),
            running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True, num_faces=1)
        detector = vision.FaceLandmarker.create_from_options(options)
        writer, written = None, 0
        head_hist = deque(maxlen=int(fps * 10))  # last ~10 s of head angles: 0.5 = your recent typical pose
        hs, haar, next_emo = None, None, 0.0
        n_frames, t_fps = 0, time.perf_counter()
        last_ms = -1
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                t = self.elapsed()
                if self.record_base is not None:
                    if writer is None:
                        h, w = frame.shape[:2]
                        self.video_path = str(self.record_base.with_suffix(".mp4"))
                        writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    # keep the video on the wall clock (repeat or drop frames), so it stays in step with the sound
                    target = int(t * fps) + 1
                    while written < target:
                        writer.write(frame)
                        written += 1
                ts = max(int(t * 1000), last_ms + 1)
                last_ms = ts
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                vals = None
                if res.face_blendshapes:
                    vals = {s.category_name: float(s.score) for s in res.face_blendshapes[0]
                            if s.category_name != "_neutral"}
                    mats = getattr(res, "facial_transformation_matrixes", None)
                    if mats is not None and len(mats):
                        ang = _euler_degrees(mats[0])
                        head_hist.append(ang)
                        arr = np.radians(np.array(head_hist))
                        mean = np.degrees(np.arctan2(np.sin(arr).mean(0), np.cos(arr).mean(0)))
                        for j, name in enumerate(HEAD_NAMES):
                            d = (ang[j] - mean[j] + 180.0) % 360.0 - 180.0
                            vals[name] = float(np.clip(0.5 + d / (2 * HEAD_RANGE_DEG), 0.0, 1.0))
                # face-emotion guess a few times a second
                if t >= next_emo:
                    next_emo = t + 1.0 / max(self.face_sample_fps, 0.5)
                    try:
                        if hs is None:
                            from ..emotion.face_emotion import FACE_VA_MAP, _get_detector, _get_hsemotion, _largest_face
                            hs, haar = _get_hsemotion(self.hsemotion_model), _get_detector()
                        box = _largest_face(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), haar)
                        if box is not None:
                            x, y, w, h = box
                            label, _sc = hs.predict_emotions(cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB),
                                                             logits=False)
                            with self._lock:
                                self.face_label = label
                                self.face_va = FACE_VA_MAP.get(label.strip().lower(), (0.0, 0.0))
                    except Exception as e:  # the face guess is optional; keep the camera running
                        print(f"[live] face emotion failed: {e}")
                        next_emo = t + 5.0
                n_frames += 1
                now = time.perf_counter()
                with self._lock:
                    self.cam_frame = frame
                    if vals is not None:
                        self.cam_values = vals
                        if self.cam_rest is None:
                            self.cam_rest = {k: v for k, v in vals.items() if k not in HEAD_NAMES}
                    if now - t_fps >= 1.0:
                        self.cam_fps, n_frames, t_fps = n_frames / (now - t_fps), 0, now
        finally:
            cap.release()
            detector.close()
            if writer is not None:
                writer.release()

    def snapshot(self):
        """Everything the panel shows, read in one go."""
        with self._lock:
            return {"emotion": self.emotion, "voice_va": self.voice_va, "voice_label": self.voice_label,
                    "face_va": self.face_va, "face_label": self.face_label, "cam_values": self.cam_values,
                    "cam_rest": self.cam_rest, "cam_frame": self.cam_frame, "cam_fps": self.cam_fps,
                    "level": self.level, "windows": self.windows_done, "proc_ms": self.last_proc_ms,
                    "elapsed": self.elapsed(), "error": self.error, "ser_error": self.ser_error}


def live_delay_s(window_s, hop_s):
    """Roughly how far the live face trails your voice (before processing time): half a window (each window
    stands for its middle moment, so its second half must be heard first) plus one hop of smooth blending."""
    return window_s / 2 + hop_s
