"""Build data/dataset/ (train/val + data.yaml) from a Roboflow YOLO export.

1. In Roboflow create a dataset version WITHOUT resize and WITHOUT augmentation
   (keep Auto-Orient), export it as YOLO format and unzip it, for example into
   data/roboflow_export/ . It contains train/, valid/, test/ folders and data.yaml.
2. From the project root:
       python scripts/split_real.py --export data/roboflow_export --dry-run
       python scripts/split_real.py --export data/roboflow_export --val-fraction 0.2

Roboflow's own split is random, which puts near-identical photos on both sides.
This script ignores it: all images are sorted by their ORIGINAL file name and the
LAST block becomes validation. If you shot scene by scene, that block is made of
whole scenes. Check the printed names to be sure the validation block is
different scenes (ideally some screw types never used in training).
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLIT_DIRS = ("train", "valid", "val", "test")


def original_key(path):
    # Roboflow renames files to <original>_jpg.rf.<hash>.jpg ; sort by the original name.
    return path.name.split(".rf.")[0].lower()


def class_names(export):
    cfg = yaml.safe_load((export / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(k): str(v) for k, v in names.items()}


def count_boxes(label_dir, names):
    counts = Counter()
    for f in label_dir.glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.split():
                counts[names.get(int(line.split()[0]), "?")] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="unzipped Roboflow YOLO export folder")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--out", default="data/dataset")
    ap.add_argument("--dry-run", action="store_true", help="only show what would happen")
    args = ap.parse_args()

    export = Path(args.export)
    names = class_names(export)

    pairs = []
    for sd in SPLIT_DIRS:
        img_dir = export / sd / "images"
        if not img_dir.exists():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() in IMG_EXT:
                pairs.append((img, export / sd / "labels" / (img.stem + ".txt")))
    if not pairs:
        raise SystemExit(f"No images found under {export}/<train|valid|test>/images")

    pairs.sort(key=lambda p: original_key(p[0]))
    keys = [original_key(p[0]) for p in pairs]
    dupes = len(keys) - len(set(keys))
    if dupes:
        print(f"WARNING: {dupes} images share an original name (augmented copies?). "
              "Re-export without augmentation.")

    n_val = max(1, round(len(pairs) * args.val_fraction))
    train, val = pairs[:-n_val], pairs[-n_val:]
    missing = sum(1 for _, lbl in pairs if not lbl.exists())

    print(f"Classes: {names}")
    print(f"{len(pairs)} images -> {len(train)} train, {len(val)} val")
    print(f"Validation block: {keys[-n_val]}  ...  {keys[-1]}")
    print(f"Last training image: {keys[-n_val - 1] if len(train) else '-'}")
    if missing:
        print(f"Note: {missing} images have no label file and count as images with no objects.")
    if args.dry_run:
        print("Dry run, nothing copied.")
        return

    out = Path(args.out)
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
        for split in ("train", "val"):
            (out / sub / split).mkdir(parents=True)

    for split, items in (("train", train), ("val", val)):
        for img, lbl in items:
            shutil.copy2(img, out / "images" / split / img.name)
            dst = out / "labels" / split / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, dst)
            else:
                dst.write_text("")

    yaml_lines = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in sorted(names.items())]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    for split in ("train", "val"):
        n_img = len(list((out / "images" / split).iterdir()))
        print(f"  {split}: {n_img} images, boxes {dict(count_boxes(out / 'labels' / split, names))}")
    print(f"Wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
