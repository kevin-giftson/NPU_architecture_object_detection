"""Evaluate the trained helmet model on the held-out test split, per class, and report
precision/recall at the confidence thresholds the board app could use.

Run in WSL:  ~/yolo-env/bin/python evaluate.py <best.pt> [data.yaml]
            default data: the webcam dataset (~/helmet/data/webcam_v1/data.yaml)
"""
import os
import sys

import numpy as np
from ultralytics import YOLO


def main():
    pt = sys.argv[1]
    data = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/helmet/data/webcam_v1/data.yaml")
    m = YOLO(pt)
    r = m.val(data=data, split="test", imgsz=640, batch=16, conf=0.001, iou=0.7, plots=True,
              project=os.path.expanduser("~/helmet/runs"), name="eval_test", exist_ok=True, verbose=True)
    names = r.names
    px = np.asarray(r.box.px)                      # confidence axis of the curves
    p_curve, r_curve, f1 = (np.asarray(c) for c in (r.box.p_curve, r.box.r_curve, r.box.f1_curve))
    print(f"\nTEST split of {data}")
    print(f"  overall  mAP50={r.box.map50:.3f}  mAP50-95={r.box.map:.3f}")
    for i, ci in enumerate(r.box.ap_class_index):
        print(f"  {names[ci]:<10} mAP50={r.box.ap50[i]:.3f}  mAP50-95={r.box.ap[i]:.3f}  "
              f"best-F1 conf={px[f1[i].argmax()]:.2f}")
    print("\n  precision / recall at a fixed confidence threshold:")
    for t in (0.25, 0.3, 0.35, 0.4, 0.5):
        k = int(np.abs(px - t).argmin())
        row = "  ".join(f"{names[ci]}: P={p_curve[i, k]:.2f} R={r_curve[i, k]:.2f}"
                        for i, ci in enumerate(r.box.ap_class_index))
        print(f"  conf {t:.2f}  {row}")


if __name__ == "__main__":
    main()
