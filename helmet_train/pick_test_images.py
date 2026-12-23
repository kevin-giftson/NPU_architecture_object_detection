"""Pick test images with both classes and record the PC (float) model's detections,
so the board's INT8 NPU output can be compared against them.

Run in WSL: ~/yolo-env/bin/python pick_test_images.py OUT_DIR
"""
import os
import random
import shutil
import sys

from ultralytics import YOLO

HOME = os.path.expanduser("~")
DATA = f"{HOME}/helmet/data/safety_helmet_v4/test"


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    cands = []
    for f in sorted(os.listdir(f"{DATA}/labels")):
        cls = [l.split()[0] for l in open(f"{DATA}/labels/{f}") if l.strip()]
        if "1" in cls and "0" in cls and len(cls) <= 12:
            cands.append(f[:-4])
    pick = random.Random(1).sample(cands, 8)
    model = YOLO(f"{HOME}/helmet/runs/y26s_640/weights/best.pt")
    with open(f"{out}/pc_reference.txt", "w") as ref:
        for i, stem in enumerate(pick):
            src = f"{DATA}/images/{stem}.jpg"
            dst = f"{out}/test_{i}.jpg"
            shutil.copy(src, dst)
            gt = [l.split()[0] for l in open(f"{DATA}/labels/{stem}.txt") if l.strip()]
            r = model.predict(src, imgsz=640, conf=0.4, verbose=False)[0]
            names = [r.names[int(c)] for c in r.boxes.cls]
            line = (f"test_{i}.jpg  labels: helmet_on={gt.count('0')} no_helmet={gt.count('1')}  "
                    f"PC model: helmet_on={names.count('helmet_on')} no_helmet={names.count('no_helmet')}")
            print(line)
            ref.write(line + "\n")


if __name__ == "__main__":
    main()
