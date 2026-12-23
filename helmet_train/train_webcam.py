"""Train YOLO26s on the webcam helmet dataset ("helmet on" / "no helmet").

Run in WSL (CUDA works there):
    ~/yolo-env/bin/python "/mnt/d/EXPLORES/object detection helmet/helmet_train/train_webcam.py"

The dataset (webcam_data/yolo, built by make_split.py) is copied into the WSL
filesystem first: reading 777 small files from /mnt/d every epoch is slow.

Starts from the earlier helmet model (YOLO26s fine-tuned on the Roboflow set)
so it already knows heads and helmets; only the webcam images are trained on.
Pass --from-coco to start from plain COCO yolo26s.pt instead.
"""
import argparse
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

HOME = Path(os.path.expanduser("~"))
PROJECT = Path("/mnt/d/EXPLORES/object detection helmet")
SRC = PROJECT / "webcam_data" / "yolo"
DST = HOME / "helmet" / "data" / "webcam_v1"
PREV = HOME / "helmet" / "runs" / "y26s_640" / "weights" / "best.pt"


def copy_dataset():
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "valid", "test"):
        shutil.copytree(SRC / split, DST / split)
    (DST / "data.yaml").write_text(
        f"path: {DST}\ntrain: train/images\nval: valid/images\ntest: test/images\n\n"
        "nc: 2\nnames:\n  0: helmet on\n  1: no helmet\n")
    for split in ("train", "valid", "test"):
        print(f"{split}: {len(list((DST / split / 'images').glob('*.jpg')))} images")
    return DST / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640)  # NPU model input is 640x640
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--from-coco", action="store_true")
    ap.add_argument("--name", default="webcam_y26s")
    a = ap.parse_args()

    data = copy_dataset()
    start = HOME / "yolo26s.pt" if a.from_coco or not PREV.exists() else PREV
    print(f"start weights: {start}")
    YOLO(str(start)).train(
        data=str(data),
        imgsz=a.imgsz,
        epochs=a.epochs,
        batch=a.batch,
        workers=4,          # WSL has ~7 GB RAM
        device=0,
        patience=30,        # stop when valid mAP has not improved for 30 epochs
        # One room, few people: lean on augmentation so the model does not just
        # memorise these backgrounds. Mosaic + scale also produce small, far-away
        # heads that the close-up captures lack.
        mosaic=1.0,
        close_mosaic=15,
        scale=0.5,
        translate=0.15,
        degrees=5.0,
        fliplr=0.5,
        hsv_h=0.015,        # keep hue shifts small: helmet yellow is the key cue
        hsv_s=0.6,
        hsv_v=0.4,
        erasing=0.3,
        project=str(HOME / "helmet" / "runs"),
        name=a.name,
        exist_ok=True,
        plots=True,
        seed=0,
    )


if __name__ == "__main__":
    main()
