"""Build data/dataset/ (train + val folders and data.yaml) from the rendered images.

Run from the project root, after scripts/convert_labels.py.

Step 1 - see which groups exist for a manifest field:
    python scripts/split_dataset.py --list Background

Step 2 - hold out WHOLE groups for validation (you choose the values):
    python scripts/split_dataset.py --field Background --val "Black desk" "Wooden desk"

Optional - add real photos exported from a labeling tool in YOLO format.
Each folder must contain images/ and labels/ sub-folders:
    python scripts/split_dataset.py --field Background --val "Black desk" ^
        --real-train data/real_train --real-val data/real_val

data/dataset is rebuilt from scratch on every run. data/raw is never changed.
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
LABELS = Path("data/converted/labels")
IMG_EXT = {".jpg", ".jpeg", ".png"}


def load_manifests():
    items = []
    for jf in sorted(RAW.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        items.append((d["image"], d["manifest"]))
    return items


def add_pair(img, lbl, out, split):
    shutil.copy2(img, out / "images" / split / img.name)
    shutil.copy2(lbl, out / "labels" / split / (img.stem + ".txt"))


def add_real(folder, out, split, stats):
    folder = Path(folder)
    for img in sorted((folder / "images").iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lbl = folder / "labels" / (img.stem + ".txt")
        if not lbl.exists():
            # A missing label file would silently mean "no screws", so skip it.
            print(f"  skipped (no label file): {img.name}")
            continue
        add_pair(img, lbl, out, split)
        stats[split] += 1


def count_boxes(folder):
    total = 0
    for f in folder.glob("*.txt"):
        total += sum(1 for line in f.read_text().splitlines() if line.strip())
    return total


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", metavar="FIELD", help="show the groups of a manifest field, then exit")
    ap.add_argument("--field", help="manifest field to split by")
    ap.add_argument("--val", nargs="+", help="values of that field to hold out for validation")
    ap.add_argument("--out", default="data/dataset")
    ap.add_argument("--real-train", help="folder with images/ and labels/ to add to train")
    ap.add_argument("--real-val", help="folder with images/ and labels/ to add to val")
    args = ap.parse_args()

    items = load_manifests()
    if not items:
        raise SystemExit("No JSON files found in data/raw")

    if args.list:
        counts = Counter(str(m.get(args.list, "?")) for _, m in items)
        print(f"Groups for '{args.list}':")
        for value, n in counts.most_common():
            print(f"  {n:4d}  {value}")
        return

    if not args.field or not args.val:
        raise SystemExit("Give --field and --val (use --list FIELD to see the options).")
    if not LABELS.exists():
        raise SystemExit("Run scripts/convert_labels.py first.")

    available = {str(m.get(args.field, "?")) for _, m in items}
    unknown = [v for v in args.val if v not in available]
    if unknown:
        raise SystemExit(f"Not found in '{args.field}': {unknown}\nAvailable: {sorted(available)}")

    out = Path(args.out)
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for split in ("train", "val"):
            (out / sub / split).mkdir(parents=True)

    val_values = set(args.val)
    stats = Counter()
    for image, manifest in items:
        split = "val" if str(manifest.get(args.field, "?")) in val_values else "train"
        img = RAW / image
        lbl = LABELS / (Path(image).stem + ".txt")
        if not lbl.exists():
            raise SystemExit(f"Missing label file {lbl}. Run scripts/convert_labels.py again.")
        add_pair(img, lbl, out, split)
        stats[split] += 1

    if args.real_train:
        add_real(args.real_train, out, "train", stats)
    if args.real_val:
        add_real(args.real_val, out, "val", stats)

    yaml = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: screw\n"
    )
    (out / "data.yaml").write_text(yaml)

    print(f"Split by '{args.field}', validation groups: {sorted(val_values)}")
    for split in ("train", "val"):
        n_img = len(list((out / "images" / split).iterdir()))
        n_box = count_boxes(out / "labels" / split)
        print(f"  {split}: {n_img} images, {n_box} screw boxes")
    if stats["train"] == 0 or stats["val"] == 0:
        print("WARNING: train or val is empty. Pick different --val values.")
    print(f"Wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
