"""
Thin CLI wrapper for the live MediaPipe -> Unity UDP streaming loop
(previously the standalone inference.py).

Run:
    python scripts/run_live_capture.py
    python scripts/run_live_capture.py --model path/to/face_landmarker_v2_with_blendshapes.task \
        --camera 1 --udp-ip 127.0.0.1 --udp-port 9000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from facepipeline.capture.live_face_stream import run_live_stream
from facepipeline.config import DEFAULT_MEDIAPIPE_MODEL_PATH, DEFAULT_UDP_IP, DEFAULT_UDP_PORT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MEDIAPIPE_MODEL_PATH,
                        help="path to face_landmarker_v2_with_blendshapes.task")
    parser.add_argument("--camera", type=int, default=0, help="camera device index")
    parser.add_argument("--udp-ip", default=DEFAULT_UDP_IP, help="UDP target IP (Unity listener)")
    parser.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT, help="UDP target port")
    parser.add_argument("--no-landmarks", action="store_true", help="don't draw the face mesh overlay")
    parser.add_argument("--no-graph", action="store_true", help="don't show the live blendshape bar graph")
    args = parser.parse_args()

    run_live_stream(
        model_path=args.model,
        camera_index=args.camera,
        udp_ip=args.udp_ip,
        udp_port=args.udp_port,
        show_landmarks=not args.no_landmarks,
        show_blendshape_graph=not args.no_graph,
    )


if __name__ == "__main__":
    main()
