r"""Build the YOLO train / valid / test dataset from the webcam images and labels.

    .venv\Scripts\python.exe helmet_train\make_split.py

Reads   webcam_data/full image/*.jpg  +  webcam_data/labels/*.txt
Writes  webcam_data/yolo/{train,valid,test}/{images,labels}  +  data.yaml

Consecutive frames are nearly identical, so frames are split in runs of
--run consecutive shots: a run goes entirely to one split. Splitting single
frames would put near-copies of test images into training and the test
score would look better than the model really is. Runs are split per
dominant class so every split gets both classes.
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["helmet on", "no helmet"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, default=ROOT / "webcam_data" / "full image")
    p.add_argument("--labels", type=Path, default=ROOT / "webcam_data" / "labels")
    p.add_argument("--out", type=Path, default=ROOT / "webcam_data" / "yolo")
    p.add_argument("--valid", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--run", type=int, default=15, help="consecutive frames kept together")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def session_of(name):
    """helmet_20261219_125551_0007 -> ('helmet', '20261219_125551')."""
    stem = Path(name).stem
    prefix, date, time, _ = stem.rsplit("_", 3)
    return prefix, f"{date}_{time}"


def main():
    a = parse_args()
    pairs = []
    for img in sorted(a.images.glob("*.jpg")):
        lab = a.labels / (img.stem + ".txt")
        if not lab.exists():
            print(f"skip, no label: {img.name}")
            continue
        classes = [int(l.split()[0]) for l in lab.read_text().splitlines() if l.strip()]
        pairs.append((img, lab, classes))

    # runs of consecutive frames within one capture session and tag
    by_session = defaultdict(list)
    for item in pairs:
        by_session[session_of(item[0].name)].append(item)
    runs = []
    for key in sorted(by_session):
        items = by_session[key]
        runs += [items[i:i + a.run] for i in range(0, len(items), a.run)]

    def dominant(run):
        c = Counter(cls for _, _, cl in run for cls in cl)
        return c.most_common(1)[0][0] if c else -1

    rng = random.Random(a.seed)
    split_of = {}
    for cls in sorted({dominant(r) for r in runs}):
        group = [i for i, r in enumerate(runs) if dominant(r) == cls]
        rng.shuffle(group)
        n_test = round(len(group) * a.test)
        n_val = round(len(group) * a.valid)
        for j, i in enumerate(group):
            split_of[i] = "test" if j < n_test else "valid" if j < n_test + n_val else "train"

    if a.out.exists():
        shutil.rmtree(a.out)
    stats = {s: Counter() for s in ("train", "valid", "test")}
    for i, run in enumerate(runs):
        s = split_of[i]
        for img, lab, classes in run:
            for sub, src in (("images", img), ("labels", lab)):
                d = a.out / s / sub
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, d / src.name)
            stats[s]["images"] += 1
            stats[s]["empty"] += not classes
            for c in classes:
                stats[s][CLASSES[c]] += 1

    (a.out / "data.yaml").write_text(
        f"path: {a.out.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(CLASSES)}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    print(f"{len(pairs)} images in {len(runs)} runs of up to {a.run} frames")
    for s, c in stats.items():
        print(f"{s:5s}: {c['images']:4d} images | {c['helmet on']:4d} helmet on | "
              f"{c['no helmet']:4d} no helmet | {c['empty']} with no head")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
