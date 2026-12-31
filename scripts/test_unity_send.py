"""Sends a simple face animation to Unity for ~6 seconds, with no panel involved.

Run with Unity in play mode and FaceReceiverUDP on the avatar:
    python scripts/test_unity_send.py            (default 127.0.0.1:9000)
    python scripts/test_unity_send.py --ip 127.0.0.1 --port 9000

Expected: the mouth opens and closes, then a smile ramps up, then both blink.
If the face moves: Unity is fine, the problem is in the panel. If it does not: it is the Unity side
(not in play mode, script not on the avatar, a different port, or a firewall prompt).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import math
import time

from facepipeline.capture.unity_sender import UnitySender
from facepipeline.config import DEFAULT_UDP_IP, DEFAULT_UDP_PORT

ap = argparse.ArgumentParser()
ap.add_argument("--ip", default=DEFAULT_UDP_IP)
ap.add_argument("--port", type=int, default=DEFAULT_UDP_PORT)
args = ap.parse_args()

sender = UnitySender(args.ip, args.port)
print(f"Sending to {args.ip}:{args.port} - watch the avatar...")
t0 = time.time()
n = 0
while (t := time.time() - t0) < 6.0:
    if t < 2:
        values = {"jawOpen": 0.5 + 0.5 * math.sin(t * 6)}
    elif t < 4:
        values = {"mouthSmileLeft": (t - 2) / 2, "mouthSmileRight": (t - 2) / 2}
    else:
        v = 1.0 if int(t * 3) % 2 else 0.0
        values = {"eyeBlinkLeft": v, "eyeBlinkRight": v}
    sender.send(values)
    n += 1
    time.sleep(1 / 30)
sender.send({"jawOpen": 0, "mouthSmileLeft": 0, "mouthSmileRight": 0, "eyeBlinkLeft": 0, "eyeBlinkRight": 0})
print(f"Done - sent {n} packets.")
