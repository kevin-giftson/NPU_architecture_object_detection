r"""Live webcam test of the helmet model on this PC.

    .venv\Scripts\python.exe helmet_train\webcam_test.py              # laptop camera (0)
    .venv\Scripts\python.exe helmet_train\webcam_test.py --cam 1      # head-worn camera

Close the Windows Camera app first: only one program can use a camera at a time.

Keys (click the window first)
    c        switch camera (0 <-> 1)
    + / -    raise / lower the confidence threshold
    s        save the current frame to webcam_data/test_snapshots (raw, no boxes)
             - save the frames the model gets wrong: they are the best images
               to label and add to the next training round
    q / Esc  quit
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
COLORS = {0: (0, 200, 0), 1: (0, 0, 235)}  # BGR: helmet on = green, no helmet = red


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=ROOT / "helmet_train" / "models" / "helmet_webcam_y26s_best.pt")
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def open_camera(index):
    """DirectShow opens the laptop camera fast; the worn camera only works via Media Foundation."""
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, api)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(5):
                ok, _ = cap.read()
                if ok:
                    return cap
        cap.release()
    return None


def main():
    a = parse_args()
    from ultralytics import YOLO  # slow import; after argparse so --help is quick

    model = YOLO(str(a.model))
    names = model.names
    print(f"model {a.model.name}: {names}")
    cam, conf = a.cam, a.conf
    cap = open_camera(cam)
    if cap is None:
        raise SystemExit(f"Camera {cam} gives no frames. Close the Windows Camera app, or try --cam {1 - cam}.")
    snap_dir = ROOT / "webcam_data" / "test_snapshots"
    win = "helmet test  [c camera | +/- conf | s save frame | q quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fps, last = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        r = model.predict(frame, conf=conf, imgsz=a.imgsz, verbose=False)[0]
        view = frame.copy()
        counts = {0: 0, 1: 0}
        for c, p, (x1, y1, x2, y2) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            c = int(c)
            counts[c] = counts.get(c, 0) + 1
            col = COLORS.get(c, (255, 255, 255))
            cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
            label = f"{names[c]} {p:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(int(y1), th + 8)
            cv2.rectangle(view, (int(x1), ty - th - 8), (int(x1) + tw + 6, ty), col, -1)
            cv2.putText(view, label, (int(x1) + 3, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        h, w = view.shape[:2]
        if counts.get(1):
            cv2.rectangle(view, (0, h - 44), (w, h), (0, 0, 200), -1)
            cv2.putText(view, f"NO HELMET x{counts[1]}", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)
        info = f"cam {cam}  conf {conf:.2f}  {fps:.1f} FPS  helmet on {counts.get(0, 0)}  no helmet {counts.get(1, 0)}"
        cv2.putText(view, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("+"), ord("=")):
            conf = min(0.95, conf + 0.05)
        elif key in (ord("-"), ord("_")):
            conf = max(0.05, conf - 0.05)
        elif key == ord("s"):
            snap_dir.mkdir(parents=True, exist_ok=True)
            path = snap_dir / f"cam{cam}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print("saved", path.name)
        elif key == ord("c"):
            cap.release()
            new = open_camera(1 - cam)
            if new is None:
                print(f"camera {1 - cam} gives no frames; staying on {cam}")
                cap = open_camera(cam)
            else:
                cam, cap = 1 - cam, new
            print("camera", cam)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
