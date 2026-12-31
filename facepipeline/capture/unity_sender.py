"""
Sends face values to the Unity FaceReceiverUDP script over UDP.

Packet format (what FaceReceiverUDP.cs parses): one datagram per frame,
"name:value|name:value|..." with ARKit blendshape names and values in 0..1.
Unity multiplies by 100 and maps ARKit names to the Character Creator 4 shape
names itself. HeadRotation is optional and not sent here. Unity only keeps the
LATEST datagram each frame, so every send carries the full set of values.

OpenFace Action Units mean nothing to the Unity script, so au_to_arkit()
converts them to approximate ARKit blendshapes first. The conversion is rough:
17 AUs cannot cover 52 shapes, so many blendshapes simply get no value.
"""

import socket

from ..config import DEFAULT_UDP_IP, DEFAULT_UDP_PORT, HEAD_NAMES, HEAD_RANGE_DEG

# AU -> ARKit blendshape(s). Approximate; when several AUs feed one shape the max is used.
AU_TO_ARKIT = {
    "AU01": ["browInnerUp"],
    "AU02": ["browOuterUpLeft", "browOuterUpRight"],
    "AU04": ["browDownLeft", "browDownRight"],
    "AU05": ["eyeWideLeft", "eyeWideRight"],
    "AU06": ["cheekSquintLeft", "cheekSquintRight"],
    "AU07": ["eyeSquintLeft", "eyeSquintRight"],
    "AU09": ["noseSneerLeft", "noseSneerRight"],
    "AU10": ["mouthUpperUpLeft", "mouthUpperUpRight"],
    "AU12": ["mouthSmileLeft", "mouthSmileRight"],
    "AU14": ["mouthDimpleLeft", "mouthDimpleRight"],
    "AU15": ["mouthFrownLeft", "mouthFrownRight"],
    "AU17": ["mouthShrugLower"],
    "AU20": ["mouthStretchLeft", "mouthStretchRight"],
    "AU23": ["mouthPressLeft", "mouthPressRight"],
    "AU25": ["mouthLowerDownLeft", "mouthLowerDownRight"],
    "AU26": ["jawOpen"],
    "AU45": ["eyeBlinkLeft", "eyeBlinkRight"],
}


def au_to_arkit(au_values):
    """{'AU12': 0.6, ...} -> {'mouthSmileLeft': 0.6, 'mouthSmileRight': 0.6, ...}"""
    out = {}
    for au, value in au_values.items():
        for name in AU_TO_ARKIT.get(au, []):
            out[name] = max(out.get(name, 0.0), float(value))
    return out


def build_packet(values):
    """ARKit-named values -> the UDP string. Values are clamped to 0..1; '.' decimals."""
    return "|".join(f"{name}:{max(0.0, min(1.0, float(v))):.4f}" for name, v in values.items())


class UnitySender:
    def __init__(self, ip=DEFAULT_UDP_IP, port=DEFAULT_UDP_PORT):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, values, send_head=False):
        """values: ARKit-named dict, or an AU-named dict (converted automatically). Head values
        (HeadPitch/Yaw/Roll, 0..1) never go out as blendshapes; with send_head they go as degrees in a
        "HeadRotation:pitch,yaw,roll" entry."""
        if values and any(name.startswith("AU") for name in values):
            values = au_to_arkit(values)
        head = None
        if values:
            if send_head and all(n in values for n in HEAD_NAMES):
                head = [(float(values[n]) - 0.5) * 2 * HEAD_RANGE_DEG for n in HEAD_NAMES]
            values = {k: v for k, v in values.items() if k not in HEAD_NAMES}
        if not values:
            return None
        packet = build_packet(values)
        if head:
            packet += "|HeadRotation:" + ",".join(f"{d:.3f}" for d in head)
        self.sock.sendto(packet.encode("utf-8"), self.addr)
        return packet

    def close(self):
        self.sock.close()
