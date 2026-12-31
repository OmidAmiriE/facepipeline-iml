"""Tests camera numbers 0-5 with each way Windows can open a camera, and says which ones give a picture.
Run: exhibition\\FindCamera.cmd  (or: python exhibition/find_camera.py)"""
import cv2

print("Looking for cameras (this takes a few seconds per number)...\n")
found = []
for idx in range(6):
    for name, code in (("default", idx), ("DirectShow", cv2.CAP_DSHOW + idx), ("Media Foundation", cv2.CAP_MSMF + idx)):
        try:
            cap = cv2.VideoCapture(code)
            ok = cap.isOpened() and cap.read()[0]
            size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}" if ok else ""
            cap.release()
        except Exception as e:
            ok, size = False, str(e)
        print(f"  camera {idx}  {name:17s} {'WORKS  ' + size if ok else '-'}")
        if ok:
            found.append(idx)
            break
print()
if found:
    print("Working camera numbers:", ", ".join(map(str, sorted(set(found)))))
    print('Put one of them in exhibition\\exhibit_settings.json as  "camera_index": <number>')
else:
    print("No camera gave a picture. Check:")
    print("  - Windows Settings > Privacy & security > Camera: camera access ON, and")
    print("    'Let desktop apps access your camera' ON")
    print("  - no other program is using it (Teams, Zoom, the Camera app, OBS, a browser tab)")
    print("  - the camera works in the Windows Camera app; USB cameras: try another port")
