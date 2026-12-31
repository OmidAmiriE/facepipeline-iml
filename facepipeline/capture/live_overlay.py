"""
Optional real-time on-screen overlay for the enrollment recording window,
toggled with 'r' (see record_video() in audio_video_recorder.py).

There's no way to run OpenFace's actual Action Unit extraction live, frame by
frame - FeatureExtraction.exe is an offline batch tool that processes a whole
video file after the fact (see facial_au/openface_extraction.py), not a
per-frame API. So "realtime FACS" here is a live proxy: MediaPipe Face
Landmarker's blendshapes, drawn the same way live_face_stream.py's preview
graph already does (mouthSmileLeft, browDownLeft, jawOpen, etc. - conceptually
related to real Action Units but not the same numbers OpenFace would produce
on this same footage, and not saved anywhere). It's clearly labeled as a
proxy in the overlay itself so it's never mistaken for a live version of the
take's actual (offline, OpenFace) FACS curve, which is still only computed
after recording, from the saved video, exactly as before.

Real-time face-emotion, on the other hand, is the *same* model as the
enrollment pipeline's actual face-emotion pass (facepipeline.emotion.face_emotion,
HSEmotion) - just called per-frame here instead of once over the saved video
afterward, so what you see live is a genuine preview of that pass's output,
not a proxy for it.

Both models only actually run every `infer_every_n` frames (default 3) to
keep the webcam preview responsive; the overlay keeps showing the last result
in between so it doesn't visibly stutter. Neither model is loaded at all
unless the overlay is actually turned on ('r') at least once during the take.
"""

import time

import cv2

from ..emotion.face_emotion import _get_detector, _get_hsemotion, _largest_face


class LiveOverlay:
    """Lazily loads HSEmotion + MediaPipe FaceLandmarker on first use (so
    turning the overlay off entirely, the common case, costs nothing) and
    keeps the last inference result so the caller can draw every frame even
    though inference itself only runs every `infer_every_n` frames."""

    def __init__(self, hsemotion_model="enet_b0_8_best_afew", infer_every_n=3):
        self.hsemotion_model = hsemotion_model
        self.infer_every_n = max(1, infer_every_n)
        self._frame_idx = 0
        self._landmarker = None
        self._face_emotion_disabled = False
        self._facs_proxy_disabled = False
        self._last_face_label = None
        self._last_face_score = 0.0
        self._last_blendshapes = None

    def _get_landmarker(self):
        if self._landmarker is None:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            from ..config import DEFAULT_MEDIAPIPE_MODEL_PATH
            base_options = mp_python.BaseOptions(model_asset_path=DEFAULT_MEDIAPIPE_MODEL_PATH)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options, running_mode=mp_vision.RunningMode.VIDEO,
                output_face_blendshapes=True, output_facial_transformation_matrixes=False,
                num_faces=1)
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def update(self, frame_bgr):
        """Call once per frame. Runs inference every infer_every_n-th call,
        otherwise reuses the last result. A model that fails once is turned
        off for the rest of this take (rather than re-raising every frame),
        so a broken HSEmotion/MediaPipe install doesn't crash the recording -
        it just means that half of the overlay stays blank."""
        self._frame_idx += 1
        if self._frame_idx % self.infer_every_n != 0:
            return

        if not self._face_emotion_disabled:
            try:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                box = _largest_face(gray, _get_detector())
                if box is not None:
                    x, y, w, h = box
                    crop = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
                    label, scores = _get_hsemotion(self.hsemotion_model).predict_emotions(crop, logits=False)
                    self._last_face_label, self._last_face_score = label, float(max(scores))
                else:
                    self._last_face_label, self._last_face_score = None, 0.0
            except Exception as e:
                print(f"[warn] live face-emotion overlay failed, disabling it for this take: {e}")
                self._face_emotion_disabled = True

        if not self._facs_proxy_disabled:
            try:
                import mediapipe as mp
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._get_landmarker().detect_for_video(mp_image, int(time.time() * 1000))
                self._last_blendshapes = result.face_blendshapes[0] if result.face_blendshapes else None
            except Exception as e:
                print(f"[warn] live FACS-proxy overlay failed, disabling it for this take: {e}")
                self._facs_proxy_disabled = True
                self._last_blendshapes = None

    def draw(self, frame_bgr):
        """Draws the last known results onto frame_bgr in place, returns it for convenience."""
        y = 60
        if self._face_emotion_disabled:
            face_txt = "Face-emotion (live): unavailable (see console warning)"
        elif self._last_face_label is not None:
            face_txt = f"Face-emotion (live): {self._last_face_label} ({self._last_face_score:.2f})"
        else:
            face_txt = "Face-emotion (live): no face detected"
        cv2.putText(frame_bgr, face_txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        y += 28

        cv2.putText(frame_bgr, "FACS proxy (live, MediaPipe blendshapes - not OpenFace AUs):",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1)
        if self._last_blendshapes:
            top = sorted(self._last_blendshapes, key=lambda s: s.score, reverse=True)
            top = [s for s in top if s.category_name != "_neutral"][:5]
            bar_x = 20
            for s in top:
                y += 22
                cv2.putText(frame_bgr, s.category_name, (bar_x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
                bar_w = int(s.score * 120)
                cv2.rectangle(frame_bgr, (bar_x + 150, y - 12), (bar_x + 150 + 120, y + 2), (60, 60, 20), -1)
                cv2.rectangle(frame_bgr, (bar_x + 150, y - 12), (bar_x + 150 + bar_w, y + 2), (0, 200, 220), -1)
        return frame_bgr
