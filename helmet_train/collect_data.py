r"""Collect webcam images for the helmet_on / no_helmet dataset.

Run:
    .venv\Scripts\python.exe helmet_train\collect_data.py
    .venv\Scripts\python.exe helmet_train\collect_data.py --cam 1 --interval 0.5

Keys (click the preview window first):
    1        tag = helmet      (you are wearing it)
    2        tag = no_helmet   (bare head, cap, hood, helmet held in hand...)
    3        tag = mixed       (several people / background only)
    SPACE    save one frame
    a        start / stop auto capture (one frame every --interval seconds)
    q / ESC  quit

Frames are saved clean (no overlay) to
    <out>/<session>/<tag>/<tag>_<session>_<nnnn>.jpg
The tag folder is only for keeping track of balance; you still draw boxes
when annotating. Auto capture skips blurry frames and frames that barely
differ from the last saved one, so you can move around freely.
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TAGS = {ord("1"): "helmet", ord("2"): "no_helmet", ord("3"): "mixed"}


def parse_args():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cam", type=int, default=0, help="camera index (0, 1, ...)")
    p.add_argument("--tag", choices=list(TAGS.values()), default="helmet", help="starting tag")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--out", type=Path, default=root / "webcam_data" / "raw")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between auto captures")
    p.add_argument("--min-sharpness", type=float, default=60.0,
                   help="Laplacian variance below this counts as blurry (auto mode only)")
    p.add_argument("--min-change", type=float, default=6.0,
                   help="mean abs pixel difference vs last saved frame (auto mode only)")
    return p.parse_args()


def open_camera(index, width, height):
    # DirectShow opens fast and honours resolution on most USB webcams on Windows.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Close the Windows Camera app and try --cam 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def sharpness(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def small_gray(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))


def main():
    args = parse_args()
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    cap = open_camera(args.cam, args.width, args.height)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {args.cam}: {w}x{h}. Saving to {args.out / session}")

    tag = args.tag
    auto = False
    counts = {t: 0 for t in TAGS.values()}
    last_saved_small = None
    last_auto = 0.0
    flash_until = 0.0
    win = "collect  [1 helmet | 2 no_helmet | 3 mixed | SPACE save | a auto | q quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def save(frame, small):
        nonlocal last_saved_small, flash_until
        folder = args.out / session / tag
        folder.mkdir(parents=True, exist_ok=True)
        counts[tag] += 1
        path = folder / f"{tag}_{session}_{counts[tag]:04d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        last_saved_small = small
        flash_until = time.time() + 0.15
        print(f"saved {path.name}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed, retrying...")
            time.sleep(0.1)
            continue

        small = small_gray(frame)
        sharp = sharpness(small)
        change = 999.0 if last_saved_small is None else float(np.mean(cv2.absdiff(small, last_saved_small)))
        now = time.time()

        if auto and now - last_auto >= args.interval:
            if sharp >= args.min_sharpness and change >= args.min_change:
                save(frame, small)
                last_auto = now

        # Overlay is drawn on a copy, never on the saved frame.
        view = frame.copy()
        if now < flash_until:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), (255, 255, 255), 12)
        color = (0, 200, 0) if tag == "helmet" else (0, 0, 230) if tag == "no_helmet" else (0, 200, 230)
        lines = [
            f"tag: {tag}   auto: {'ON' if auto else 'off'} ({args.interval}s)",
            f"sharp {sharp:.0f}{' BLURRY' if sharp < args.min_sharpness else ''}   change {min(change, 99):.1f}",
            "saved  " + "  ".join(f"{k}:{v}" for k, v in counts.items()),
        ]
        for i, text in enumerate(lines):
            y = 22 + i * 22
            cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in TAGS:
            tag = TAGS[key]
            print(f"tag -> {tag}")
        elif key == ord(" "):
            save(frame, small)
        elif key == ord("a"):
            auto = not auto
            last_auto = 0.0
            print(f"auto capture {'ON' if auto else 'off'}")
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done:", counts, "->", args.out / session)


if __name__ == "__main__":
    main()
