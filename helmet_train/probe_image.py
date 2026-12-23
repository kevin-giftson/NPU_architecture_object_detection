"""Print every detection (down to a low confidence) the trained model finds in an image.
Run in WSL: ~/yolo-env/bin/python probe_image.py IMAGE [CONF]
"""
import os
import sys

from ultralytics import YOLO

if __name__ == "__main__":
    img = sys.argv[1]
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    m = YOLO(os.path.expanduser("~/helmet/runs/y26s_640/weights/best.pt"))
    r = m.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    print(f"{img}: {len(r.boxes)} detections >= {conf}")
    for c, p, b in list(zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy))[:10]:
        print(f"  {r.names[int(c)]:<10} {float(p):.3f}  box {[int(v) for v in b]}")
