r"""Auto-label the webcam images with the trained helmet model, then flag the doubtful ones.

    .venv\Scripts\python.exe helmet_train\autolabel.py            # label images that have no label yet
    .venv\Scripts\python.exe helmet_train\autolabel.py --overwrite  # redo every image

Writes YOLO labels (0 = "helmet on", 1 = "no helmet") to webcam_data/labels/,
plus webcam_data/labels/review.txt: one flagged image per line with the reason.
Review those with:
    .venv\Scripts\python.exe helmet_train\annotate.py --review

How each box is decided
  - The model finds the heads; boxes that overlap the same head are merged
    (the most confident one is kept).
  - The class comes from helmet colour, not from the model or the file name:
    a head whose top part holds enough helmet-yellow is "helmet on", otherwise
    "no helmet". On these images the model calls many bare heads "helmet on",
    and several helmet_* sessions were shot bare-headed, so neither is reliable.
An image is flagged when
  - the model found no head, or only a weak one on a second, low-confidence pass,
  - the yellow amount is borderline,
  - a box may be a helmet held in the hand (boxes that clearly are one are removed:
    a helmet on its own is not a head),
  - a no_helmet_* shot comes out "helmet on" (helmet held near the head?),
  - a box is below --sure confidence (its position may be off).
Contact sheets of the flagged images, with boxes drawn, go to webcam_data/review_sheets/.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate import CLASSES, COLORS, ROOT, file_tag, label_path, list_images, write_labels  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=ROOT / "webcam_data" / "full image")
    p.add_argument("--labels", type=Path, default=ROOT / "webcam_data" / "labels")
    p.add_argument("--model", type=Path, default=ROOT / "helmet_train" / "models" / "helmet_y26s_best.pt")
    p.add_argument("--conf", type=float, default=0.25, help="keep boxes at or above this confidence")
    p.add_argument("--sure", type=float, default=0.45, help="boxes below this confidence are flagged")
    p.add_argument("--yellow", type=float, default=0.03, help="helmet-yellow fraction for 'helmet on'")
    p.add_argument("--overwrite", action="store_true", help="relabel images that already have labels")
    p.add_argument("--sheets", type=Path, default=ROOT / "webcam_data" / "review_sheets")
    return p.parse_args()


def _yellow(im, x1, ya, x2, yb, h_lo, h_hi, s_min, v_min):
    region = im[int(max(0, ya)):int(max(0, yb)), int(max(0, x1)):int(max(0, x2))]
    if region.size == 0:
        return 0.0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 0] >= h_lo) & (hsv[..., 0] <= h_hi) & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min))
    return float(mask.mean())


def yellow_fraction(im, box):
    """Helmet-yellow share in the top of a head box (plus a little above it).

    Loose enough for pale, over-exposed helmets far from the camera; on these
    images bare heads stay at or below 0.005 and worn helmets at or above 0.06.
    """
    x1, y1, x2, y2 = box
    bh = y2 - y1
    return _yellow(im, x1, y1 - 0.15 * bh, x2, y1 + 0.45 * bh, 18, 38, 40, 120)


def loose_helmet_fraction(im, box):
    """Strong-yellow share in the bottom half of the box.

    A worn helmet leaves a face there (<= 0.08 on these images); a box around
    a helmet held in the hand is helmet top to bottom (>= 0.3).
    """
    x1, y1, x2, y2 = box
    return _yellow(im, x1, y1 + 0.5 * (y2 - y1), x2, y2, 15, 40, 90, 90)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_heads(dets, thr=0.45):
    """dets: list of (conf, x1, y1, x2, y2); keep the most confident box per head."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[0]):
        if all(iou(d[1:], k[1:]) < thr for k in kept):
            kept.append(d)
    return kept


def head_boxes(result):
    """Merged head boxes (conf, x1, y1, x2, y2), without slivers: a head is never 2x taller than wide."""
    dets = [(float(p), *map(float, xyxy)) for p, xyxy in zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
    dets = [d for d in dets if (d[3] - d[1]) >= 0.45 * (d[4] - d[2])]
    return merge_heads(dets)


def reasons_for(tag, boxes, yellows, maybe_loose):
    """boxes: list of (cls, conf, x1, y1, x2, y2); yellows: yellow fraction per box."""
    why = []
    if not boxes:
        why.append("no head found")
    if any(0.01 <= y < 0.05 for y in yellows):
        why.append(f"borderline yellow {max(yellows):.3f}")
    if maybe_loose:
        why.append("helmet held in hand?")
    if tag == "no_helmet" and any(b[0] == 0 for b in boxes):
        why.append('no_helmet shot labelled "helmet on"')
    low = [b[1] for b in boxes if b[1] < SURE]
    if low:
        why.append(f"low confidence {min(low):.2f}")
    return why


def contact_sheets(items, out_dir, per_sheet=24, cols=6, tw=320):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()
    th = tw * 3 // 4
    for s in range(0, len(items), per_sheet):
        chunk = items[s:s + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = None
        tiles = []
        for n, (img_path, boxes, why) in enumerate(chunk):
            im = cv2.imread(str(img_path))
            for c, conf, x1, y1, x2, y2 in boxes:
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 4)
                cv2.putText(im, f"{CLASSES[c]} {conf:.2f}", (int(x1) + 4, int(y1) + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[c], 2, cv2.LINE_AA)
            im = cv2.resize(im, (tw, th))
            cv2.rectangle(im, (0, 0), (tw, 22), (0, 0, 0), -1)
            cv2.putText(im, f"#{s + n + 1} {why[0][:34]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) < rows * cols:
            tiles.append(tiles[0] * 0)
        sheet = cv2.vconcat([cv2.hconcat(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(out_dir / f"sheet_{s // per_sheet + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    global SURE, YELLOW
    args = parse_args()
    SURE, YELLOW = args.sure, args.yellow
    from ultralytics import YOLO
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))
    images = list_images(args.images)
    print(f"{len(images)} images, model on {'GPU' if device == 0 else 'CPU'}")

    flagged, counts, skipped, dropped = [], [0, 0], 0, 0
    for i, img_path in enumerate(images, 1):
        lp = label_path(img_path, args)
        if lp.exists() and not args.overwrite:
            skipped += 1
            continue
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        r = model.predict(im, conf=args.conf, device=device, verbose=False)[0]
        heads = head_boxes(r)
        rescued = False
        if not heads:  # second try: the best head-shaped box at very low confidence
            weak = head_boxes(model.predict(im, conf=0.05, device=device, verbose=False)[0])
            heads, rescued = weak[:1], bool(weak)
        loose = [loose_helmet_fraction(im, hd[1:]) for hd in heads]
        dropped += sum(1 for f in loose if f >= 0.2)
        maybe_loose = any(0.1 <= f < 0.2 for f in loose)
        heads = [hd for hd, f in zip(heads, loose) if f < 0.2]  # a helmet on its own is not a head
        yellows = [yellow_fraction(im, hd[1:]) for hd in heads]
        boxes = [(0 if y >= YELLOW else 1, *hd) for hd, y in zip(heads, yellows)]
        write_labels(lp, [[c, x1, y1, x2, y2] for c, _, x1, y1, x2, y2 in boxes], w, h)
        for bx in boxes:
            counts[bx[0]] += 1
        why = reasons_for(file_tag(img_path), boxes, yellows, maybe_loose)
        if rescued:
            why.insert(0, "weak box from 2nd pass, check it")
        if why:
            flagged.append((img_path, boxes, why))
        if i % 100 == 0:
            print(f"  {i}/{len(images)}")

    args.labels.mkdir(parents=True, exist_ok=True)
    (args.labels / "review.txt").write_text(
        "".join(f"{p.relative_to(args.images)}\t{'; '.join(why)}\n" for p, _, why in flagged))
    contact_sheets(flagged, args.sheets)

    print(f"Labelled {len(images) - skipped} images ({skipped} already had labels): "
          f'{counts[0]} "helmet on" boxes, {counts[1]} "no helmet" boxes')
    print(f"Dropped {dropped} boxes around helmets held in the hand (not a head)")
    tally = {}
    for _, _, why in flagged:
        for reason in why:
            key = reason.split(" 0.")[0]
            tally[key] = tally.get(key, 0) + 1
    print(f"Flagged {len(flagged)} for review -> {args.labels / 'review.txt'}")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")
    print(f"Contact sheets -> {args.sheets}")


SURE, YELLOW = 0.45, 0.03

if __name__ == "__main__":
    main()
