"""
Live MediaPipe Face Landmarker capture -> UDP streaming into Unity.

This is what the original inference.py did (despite its filename, it is not
the pipeline's "Inference" stage - it's the pre-existing real-time
webcam -> Unity link). Refactored into a parameterized function so it can be
invoked with different models/cameras/UDP targets, and so its cleanup
(socket, camera, OpenCV windows) is guaranteed via try/finally instead of
relying on the process being killed.

Wire format (unchanged from the original): a single UDP packet per frame,
pipe-delimited "name:score" pairs for every blendshape except "_neutral",
followed by "HeadRotation:pitch,yaw,roll".
"""

import math
import socket
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from ..config import DEFAULT_MEDIAPIPE_MODEL_PATH, DEFAULT_UDP_IP, DEFAULT_UDP_PORT
from .mediapipe_viz import draw_landmarks_on_image


def get_euler_angles(matrix):
    """Extract pitch, yaw, and roll (degrees) from a 4x4 transformation matrix."""
    r11, r12, r13 = matrix[0][0], matrix[0][1], matrix[0][2]
    r21, r22, r23 = matrix[1][0], matrix[1][1], matrix[1][2]
    r31, r32, r33 = matrix[2][0], matrix[2][1], matrix[2][2]

    sy = math.sqrt(r11 * r11 + r21 * r21)
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(r32, r33)
        y = math.atan2(-r31, sy)
        z = math.atan2(r21, r11)
    else:
        x = math.atan2(-r23, r22)
        y = math.atan2(-r31, sy)
        z = 0

    return math.degrees(x), math.degrees(y), math.degrees(z)


def draw_live_blendshapes(blendshapes, max_bars=10):
    """Draws a real-time bar graph of the most active blendshapes using OpenCV."""
    graph_img = np.zeros((400, 450, 3), dtype=np.uint8)
    graph_img[:] = (30, 30, 30)

    sorted_shapes = sorted(blendshapes, key=lambda x: x.score, reverse=True)
    top_shapes = [s for s in sorted_shapes if s.category_name != '_neutral'][:max_bars]

    y_offset = 35
    for shape in top_shapes:
        name = shape.category_name
        score = shape.score

        cv2.putText(graph_img, f"{name}: {score:.2f}", (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        bar_max_width = 200
        bar_width = int(score * bar_max_width)

        cv2.rectangle(graph_img, (220, y_offset - 12), (220 + bar_max_width, y_offset + 4), (0, 70, 0), -1)
        cv2.rectangle(graph_img, (220, y_offset - 12), (220 + bar_width, y_offset + 4), (0, 255, 0), -1)

        y_offset += 35

    return graph_img


def run_live_stream(model_path=DEFAULT_MEDIAPIPE_MODEL_PATH, camera_index=0,
                     udp_ip=DEFAULT_UDP_IP, udp_port=DEFAULT_UDP_PORT,
                     show_landmarks=True, show_blendshape_graph=True):
    """
    Runs the live webcam -> MediaPipe -> UDP loop until 'q' is pressed.
    Preserves the exact original UDP packet format.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(camera_index)

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            frame_timestamp_ms = int(time.time() * 1000)

            detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

            if detection_result.face_landmarks:
                if show_landmarks:
                    annotated_image = draw_landmarks_on_image(rgb_frame, detection_result)
                    display_frame = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
                else:
                    display_frame = frame

                blendshapes = detection_result.face_blendshapes[0]

                if show_blendshape_graph:
                    graph_frame = draw_live_blendshapes(blendshapes, max_bars=10)
                    cv2.imshow('Live Blendshapes', graph_frame)

                matrix = detection_result.facial_transformation_matrixes[0]
                pitch, yaw, roll = get_euler_angles(matrix)

                shape_strings = [f"{s.category_name}:{s.score}" for s in blendshapes if s.category_name != '_neutral']
                shape_strings.append(f"HeadRotation:{pitch},{yaw},{roll}")

                packet_string = "|".join(shape_strings)
                sock.sendto(packet_string.encode('utf-8'), (udp_ip, udp_port))

            else:
                display_frame = frame
                if show_blendshape_graph:
                    cv2.imshow('Live Blendshapes', np.zeros((400, 450, 3), dtype=np.uint8))

            cv2.imshow('Face Landmarker', display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        sock.close()
