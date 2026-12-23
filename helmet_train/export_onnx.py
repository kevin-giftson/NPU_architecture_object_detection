"""Export the trained helmet model to ONNX (same settings as the working COCO model),
cut it at the 6 head outputs the A733 app expects, and build the calibration set.

Run in WSL:  ~/yolo-env/bin/python export_onnx.py <best.pt> [--data DIR] [--name NAME]
             --data  dataset root whose train+valid images calibrate the INT8 model
                     (default: the webcam dataset ~/helmet/data/webcam_v1)
             --name  output base name (default helmet_webcam_y26s)
Output:      ~/radxa-npu/model-zoo/.../examples/helmet/convert_model/<NAME>_6.onnx
             ~/radxa-npu/model-zoo/.../examples/helmet/dataset/calib_100/{*.jpg,dataset.txt}
"""
import argparse
import os
import random
import shutil
import sys

import cv2
import onnx
from ultralytics import YOLO

HOME = os.path.expanduser("~")
MZ = f"{HOME}/radxa-npu/model-zoo/awnpu_model_zoo-v0.9.0-20260116-83a67d4b"
OUT = f"{MZ}/examples/helmet"
HEAD_OUTPUTS = [f"/model.23/Reshape{s}_output_0" for s in ["", "_1", "_2", "_3", "_4", "_5"]]


def letterbox(img, size=640):
    # identical geometry to yolo26_frame_pre.cpp / the Model Zoo preprocessing
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    rw, rh = int(round(w * s)), int(round(h * s))
    top, left = int(round((size - rh) / 2 - 0.1)), int(round((size - rw) / 2 - 0.1))
    img = cv2.resize(img, (rw, rh))
    return cv2.copyMakeBorder(img, top, size - rh - top, left, size - rw - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("--data", default=f"{HOME}/helmet/data/webcam_v1")
    ap.add_argument("--name", default="helmet_webcam_y26s")
    a = ap.parse_args()
    pt = a.pt
    os.makedirs(f"{OUT}/convert_model", exist_ok=True)

    # 1. ONNX export (static 640x640, opset 16, simplified) - same as the COCO model
    onnx_path = YOLO(pt).export(format="onnx", imgsz=640, opset=16, simplify=True, dynamic=False)
    print("exported", onnx_path)

    # 2. cut at the 6 raw head tensors (boxes x3 strides, class logits x3 strides)
    full = onnx.load(onnx_path)
    names = {o for n in full.graph.node for o in n.output}
    missing = [t for t in HEAD_OUTPUTS if t not in names]
    if missing:
        sys.exit(f"head tensors not found in graph: {missing}")
    cut = f"{OUT}/convert_model/{a.name}_6.onnx"
    onnx.utils.extract_model(onnx_path, cut, ["images"], HEAD_OUTPUTS)
    m = onnx.load(cut)
    onnx.checker.check_model(m)
    for o in m.graph.output:
        print("  output", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])

    # 3. calibration set: 100 train+valid images (never test), letterboxed to 640 like the app does
    cal = f"{OUT}/dataset/calib_100"
    shutil.rmtree(cal, ignore_errors=True)
    os.makedirs(cal)
    imgs = sorted(f"{a.data}/{s}/images/{n}" for s in ("train", "valid")
                  for n in os.listdir(f"{a.data}/{s}/images"))
    pick = random.Random(0).sample(imgs, min(100, len(imgs)))
    with open(f"{cal}/dataset.txt", "w") as f:
        for i, path in enumerate(pick):
            img = cv2.imread(path)
            cv2.imwrite(f"{cal}/calib_{i:03d}.jpg", letterbox(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            f.write(f"./calib_{i:03d}.jpg\n")
    print("calibration images:", cal)


if __name__ == "__main__":
    main()
