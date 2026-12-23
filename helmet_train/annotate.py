r"""Box annotator for the webcam helmet images (YOLO format).

Annotate:
    .venv\Scripts\python.exe helmet_train\annotate.py
Export a train/valid dataset when done:
    .venv\Scripts\python.exe helmet_train\annotate.py --export

Images are read from webcam_data/full image/** and labels are written to
webcam_data/labels/<same sub-path>.txt, one line per box:
    <class> <x_center> <y_center> <width> <height>   (all 0..1)
Classes: 0 = "helmet on", 1 = "no helmet" (same ids as the trained model and
the Roboflow "Safety Helmet" dataset, so they can be merged).

If the trained model is found, every image that has no label yet is
pre-labelled when you open it; check the boxes, fix them, move on.
Moving to another image saves the current one. An image saved with no
boxes is a valid "no head in view" example.

Mouse
    left drag on empty area   draw a new box with the current class
    left click on a box       select it
    left drag a box corner    resize it;  drag inside a box: move it
    right click on a box      delete it
Keys
    1 / 2          current class helmet_on / no_helmet (also changes the selected box)
    c              toggle the selected box's class
    x / Delete     delete the selected box
    z              undo the last change
    r              remove all boxes on this image
    p              re-run the model on this image
    d / Right / Space   save, next image
    a / Left            save, previous image
    n              save, jump to the next unlabelled image
    h              show / hide help
    q / Esc        save and quit
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["helmet on", "no helmet"]
COLORS = [(0, 200, 0), (0, 0, 235)]  # BGR: green, red
KEY_LEFT, KEY_RIGHT, KEY_DELETE = 2424832, 2555904, 3014656
HANDLE = 10  # px (display) to grab a corner


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=ROOT / "webcam_data" / "full image")
    p.add_argument("--labels", type=Path, default=ROOT / "webcam_data" / "labels")
    p.add_argument("--model", type=Path, default=ROOT / "helmet_train" / "models" / "helmet_y26s_best.pt")
    p.add_argument("--no-model", action="store_true", help="do not pre-label with the model")
    p.add_argument("--conf", type=float, default=0.3, help="model confidence for pre-labels")
    p.add_argument("--scale", type=float, default=1.6, help="display zoom")
    p.add_argument("--review", action="store_true",
                   help="open only the images listed in <labels>/review.txt (made by autolabel.py)")
    p.add_argument("--export", action="store_true", help="build webcam_data/yolo train/valid split and exit")
    p.add_argument("--val", type=float, default=0.15, help="validation fraction for --export")
    p.add_argument("--out", type=Path, default=ROOT / "webcam_data" / "yolo")
    return p.parse_args()


def list_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in exts)


def file_tag(img):
    """Capture tag (helmet / no_helmet / mixed) from the folder or the file name prefix."""
    for tag in ("no_helmet", "helmet", "mixed"):
        if img.parent.name == tag or img.name.startswith(tag + "_"):
            return tag
    return None


def label_path(img, args):
    return (args.labels / img.relative_to(args.images)).with_suffix(".txt")


def read_labels(path, w, h):
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
            boxes.append([c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return boxes


def write_labels(path, boxes, w, h):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
        y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class Annotator:
    def __init__(self, args):
        self.args = args
        self.images = list_images(args.images)
        self.notes = {}
        if args.review:
            listed = args.labels / "review.txt"
            if not listed.exists():
                sys.exit(f"{listed} not found; run helmet_train\\autolabel.py first.")
            self.notes = dict((line.split("\t") + [""])[:2] for line in listed.read_text().splitlines() if line.strip())
            self.images = [p for p in self.images if str(p.relative_to(args.images)) in self.notes]
            print(f"Review mode: {len(self.images)} flagged images")
        if not self.images:
            sys.exit(f"No images found in {args.images}")
        self.model = None
        if not args.no_model and args.model.exists():
            print(f"Loading model {args.model.name} for pre-labels...")
            from ultralytics import YOLO
            self.model = YOLO(str(args.model))
        elif not args.no_model:
            print(f"Model not found at {args.model}; annotating without pre-labels.")
        self.s = args.scale
        self.cls = 0
        self.sel = None
        self.drag = None  # (mode, box index or None, start point, original box)
        self.mouse = (0, 0)
        self.show_help = True
        self.win = "annotate"
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.win, self.on_mouse)
        self.idx = next((i for i, p in enumerate(self.images) if not label_path(p, args).exists()), 0)
        self.load()

    # ---------- image state ----------
    def load(self):
        self.path = self.images[self.idx]
        self.img = cv2.imread(str(self.path))
        self.h, self.w = self.img.shape[:2]
        self.lpath = label_path(self.path, self.args)
        self.saved = self.lpath.exists()
        self.boxes = read_labels(self.lpath, self.w, self.h) if self.saved else self.predict()
        self.history = []
        self.sel = None
        tag = file_tag(self.path)
        if tag in ("helmet", "no_helmet"):
            self.cls = 0 if tag == "helmet" else 1

    def predict(self):
        if self.model is None:
            return []
        r = self.model.predict(self.img, conf=self.args.conf, verbose=False)[0]
        return [[int(c), *map(float, xyxy)] for c, xyxy in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]

    def save(self):
        write_labels(self.lpath, self.boxes, self.w, self.h)
        self.saved = True

    def go(self, idx):
        self.save()
        self.idx = max(0, min(len(self.images) - 1, idx))
        self.load()

    def snapshot(self):
        self.history.append([b[:] for b in self.boxes])
        self.history = self.history[-50:]

    # ---------- geometry ----------
    def to_img(self, x, y):
        return x / self.s, y / self.s

    def hit(self, x, y):
        """Return (box index, corner index or None) under display point (x, y)."""
        best = None
        for i, (_, x1, y1, x2, y2) in enumerate(self.boxes):
            corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            for k, (cx, cy) in enumerate(corners):
                if abs(cx * self.s - x) <= HANDLE and abs(cy * self.s - y) <= HANDLE:
                    return i, k
            if x1 * self.s <= x <= x2 * self.s and y1 * self.s <= y <= y2 * self.s:
                area = (x2 - x1) * (y2 - y1)
                if best is None or area < best[1]:
                    best = (i, area)  # prefer the smallest box when nested
        return (best[0], None) if best else (None, None)

    # ---------- mouse ----------
    def on_mouse(self, event, x, y, flags, _):
        self.mouse = (x, y)
        ix, iy = self.to_img(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            i, corner = self.hit(x, y)
            self.snapshot()
            if i is None:
                self.boxes.append([self.cls, ix, iy, ix, iy])
                self.sel = len(self.boxes) - 1
                self.drag = ("new", self.sel, (ix, iy), None)
            else:
                self.sel = i
                mode = "corner" if corner is not None else "move"
                self.drag = (mode, i, (ix, iy), (self.boxes[i][:], corner))
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            mode, i, (sx, sy), orig = self.drag
            b = self.boxes[i]
            if mode == "new":
                b[3], b[4] = ix, iy
            elif mode == "move":
                ob = orig[0]
                dx, dy = ix - sx, iy - sy
                b[1:] = [ob[1] + dx, ob[2] + dy, ob[3] + dx, ob[4] + dy]
            else:
                ob, k = orig
                b[1:] = ob[1:]
                if k in (0, 3):
                    b[1] = ix
                else:
                    b[3] = ix
                if k in (0, 1):
                    b[2] = iy
                else:
                    b[4] = iy
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            mode, i, _, _ = self.drag
            b = self.boxes[i]
            b[1], b[3] = sorted((max(0, min(self.w, b[1])), max(0, min(self.w, b[3]))))
            b[2], b[4] = sorted((max(0, min(self.h, b[2])), max(0, min(self.h, b[4]))))
            if b[3] - b[1] < 4 or b[4] - b[2] < 4:
                if mode == "new":  # a click, not a drag
                    self.boxes.pop(i)
                    self.history.pop()
                    self.sel = None
                else:
                    self.boxes[i][1:] = self.drag[3][0][1:]
            self.drag = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            i, _ = self.hit(x, y)
            if i is not None:
                self.snapshot()
                self.boxes.pop(i)
                self.sel = None

    # ---------- drawing ----------
    def render(self):
        view = cv2.resize(self.img, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_LINEAR)
        vh, vw = view.shape[:2]
        for i, (c, x1, y1, x2, y2) in enumerate(self.boxes):
            p1 = (int(min(x1, x2) * self.s), int(min(y1, y2) * self.s))
            p2 = (int(max(x1, x2) * self.s), int(max(y1, y2) * self.s))
            thick = 3 if i == self.sel else 2
            cv2.rectangle(view, p1, p2, COLORS[c], thick)
            label = CLASSES[c]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = p1[1] - 6 if p1[1] - th - 8 > 0 else p1[1] + th + 6
            cv2.rectangle(view, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty + 4), COLORS[c], -1)
            cv2.putText(view, label, (p1[0] + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if i == self.sel:
                for cx, cy in [(p1[0], p1[1]), (p2[0], p1[1]), (p2[0], p2[1]), (p1[0], p2[1])]:
                    cv2.rectangle(view, (cx - 5, cy - 5), (cx + 5, cy + 5), (255, 255, 255), -1)
        mx, my = self.mouse
        cv2.line(view, (mx, 0), (mx, vh), (200, 200, 200), 1)
        cv2.line(view, (0, my), (vw, my), (200, 200, 200), 1)

        done = self.done_count()
        state = "saved" if self.saved else "NEW - check pre-labels" if self.model else "NEW"
        status = (f"{self.idx + 1}/{len(self.images)}   {self.path.parent.parent.name}/{self.path.parent.name}   "
                  f"[{state}]   boxes {len(self.boxes)}   done {done}/{len(self.images)}")
        note = self.notes.get(str(self.path.relative_to(self.args.images)))
        if note:
            cv2.rectangle(view, (0, 0), (vw, 30), (0, 0, 0), -1)
            cv2.putText(view, "TO FIX: " + note, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
        help_lines = ["drag: new box   drag corner: resize   drag inside: move   right-click: delete",
                      "1/2 class   c toggle   x delete   z undo   r clear   p re-predict",
                      "d / Space / -> next   a / <- prev   n next unlabelled   h hide help   q quit"]
        extra = 20 * len(help_lines) + 6 if self.show_help else 0
        bar = cv2.copyMakeBorder(view, 0, 56 + extra, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(bar, status, (10, vh + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(bar, f"draw class: {CLASSES[self.cls]}  (1/2)", (10, vh + 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[self.cls], 2, cv2.LINE_AA)
        if self.show_help:
            for k, t in enumerate(help_lines):
                cv2.putText(bar, t, (10, vh + 72 + k * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (170, 170, 170), 1, cv2.LINE_AA)
        return bar

    _done, _done_idx = 0, -1

    def done_count(self):
        # Recount only when the image changes: 800+ file checks every frame would lag the UI.
        if self._done_idx != self.idx:
            self._done = sum(1 for p in self.images if label_path(p, self.args).exists())
            self._done_idx = self.idx
        return self._done

    # ---------- main loop ----------
    def run(self):
        while True:
            cv2.imshow(self.win, self.render())
            key = cv2.waitKeyEx(15)
            if key == -1:
                if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
                    self.save()
                    break
                continue
            ch = key & 0xFF if key < 256 else None
            if ch in (ord("q"), 27):
                self.save()
                break
            elif ch in (ord("d"), ord(" ")) or key == KEY_RIGHT:
                self.go(self.idx + 1)
            elif ch == ord("a") or key == KEY_LEFT:
                self.go(self.idx - 1)
            elif ch == ord("n"):
                self.save()
                nxt = next((i for i in list(range(self.idx + 1, len(self.images))) + list(range(self.idx))
                            if not label_path(self.images[i], self.args).exists()), None)
                if nxt is None:
                    print("Every image has a label file.")
                else:
                    self.idx = nxt
                    self.load()
            elif ch in (ord("1"), ord("2")):
                self.cls = ch - ord("1")
                if self.sel is not None:
                    self.snapshot()
                    self.boxes[self.sel][0] = self.cls
            elif ch == ord("c") and self.sel is not None:
                self.snapshot()
                self.boxes[self.sel][0] ^= 1
            elif (ch == ord("x") or key == KEY_DELETE) and self.sel is not None:
                self.snapshot()
                self.boxes.pop(self.sel)
                self.sel = None
            elif ch == ord("z") and self.history:
                self.boxes = self.history.pop()
                self.sel = None
            elif ch == ord("r"):
                self.snapshot()
                self.boxes = []
                self.sel = None
            elif ch == ord("p"):
                self.snapshot()
                self.boxes = self.predict()
                self.sel = None
            elif ch == ord("h"):
                self.show_help = not self.show_help
        cv2.destroyAllWindows()
        done = sum(1 for p in self.images if label_path(p, self.args).exists())
        print(f"Saved. {done}/{len(self.images)} images labelled -> {self.args.labels}")


def export(args):
    """Copy labelled images into a YOLO train/valid split.

    Frames are grouped in runs of 20 consecutive shots before the split so
    near-identical neighbours never land on both sides (that would inflate
    validation scores).
    """
    pairs = [(p, label_path(p, args)) for p in list_images(args.images)]
    pairs = [(p, l) for p, l in pairs if l.exists()]
    if not pairs:
        sys.exit("No labelled images yet.")
    groups = {}
    for i, (p, l) in enumerate(pairs):
        groups.setdefault((p.parent, i // 20), []).append((p, l))
    keys = sorted(groups, key=str)
    random.Random(0).shuffle(keys)
    n_val = max(1, round(len(keys) * args.val))
    split = {k: ("valid" if j < n_val else "train") for j, k in enumerate(keys)}
    if args.out.exists():
        shutil.rmtree(args.out)
    counts = {"train": [0, 0, 0], "valid": [0, 0, 0]}  # images, helmet_on, no_helmet
    for k, items in groups.items():
        s = split[k]
        for p, l in items:
            name = "_".join(p.relative_to(args.images).parts)
            for sub, src, dst in (("images", p, name), ("labels", l, Path(name).with_suffix(".txt").name)):
                (args.out / s / sub).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, args.out / s / sub / dst)
            counts[s][0] += 1
            for line in l.read_text().splitlines():
                if line.strip():
                    counts[s][1 + int(line.split()[0])] += 1
    (args.out / "data.yaml").write_text(
        f"path: {args.out.as_posix()}\ntrain: train/images\nval: valid/images\n\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    for s, (n, a, b) in counts.items():
        print(f"{s:5s}: {n} images, {a} 'helmet on' boxes, {b} 'no helmet' boxes")
    print(f"Written to {args.out} (data.yaml included)")


if __name__ == "__main__":
    a = parse_args()
    if a.export:
        export(a)
    else:
        Annotator(a).run()
