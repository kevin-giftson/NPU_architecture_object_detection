"""Fine-tune YOLO26s for head-level helmet detection (helmet_on / no_helmet).

Run in WSL:  ~/yolo-env/bin/python train.py [--smoke] [--imgsz 640] [--epochs 100]
"""
import argparse
import os

from ultralytics import YOLO

HOME = os.path.expanduser("~")
DATA = f"{HOME}/helmet/data/safety_helmet_v4/data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of the data to check the setup")
    ap.add_argument("--imgsz", type=int, default=640)   # NPU model input is 640x640
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    model = YOLO(f"{HOME}/yolo26s.pt")   # COCO-pretrained start point
    model.train(
        data=DATA,
        imgsz=a.imgsz,
        epochs=1 if a.smoke else a.epochs,
        fraction=0.05 if a.smoke else 1.0,
        batch=a.batch,
        workers=4,            # WSL has ~7 GB RAM
        cache=False,
        device=0,
        patience=25,          # stop early if val mAP stops improving
        # The Roboflow train set already contains 4-image mosaics, so use less of our own
        # mosaic to avoid tiny, over-cut heads; turn it off for the last 15 epochs.
        mosaic=0.5,
        close_mosaic=15,
        fliplr=0.5,
        project=f"{HOME}/helmet/runs",
        name=a.name or ("smoke" if a.smoke else f"y26s_{a.imgsz}"),
        exist_ok=a.smoke,
        plots=True,
        seed=0,
    )


if __name__ == "__main__":
    main()
