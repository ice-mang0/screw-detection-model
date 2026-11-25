"""Evaluate trained weights on the validation set and find the worst images.

Run from the project root:
    python training/evaluate.py --weights runs/detect/baseline/weights/best.pt

Prints precision, recall, mAP@0.5 and mAP@0.5:0.95, then writes
runs/eval/<name>/counts.csv (true vs predicted screw count per image) and saves
annotated copies of the images where the count is most wrong. Those are good
failure-case candidates for the write-up, but a correct count can still hide
wrong boxes, so look at the images too.
"""
import argparse
import csv
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/dataset/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for the count check and saved images")
    ap.add_argument("--worst", type=int, default=10, help="how many worst images to save")
    ap.add_argument("--name", default="eval")
    args = ap.parse_args()

    model = YOLO(args.weights)

    # Standard metrics (Ultralytics evaluates with a very low confidence threshold).
    m = model.val(data=args.data, imgsz=args.imgsz, split="val", device=0, plots=True, name=args.name)
    print("\n=== Validation metrics ===")
    print(f"precision : {m.box.mp:.3f}")
    print(f"recall    : {m.box.mr:.3f}")
    print(f"mAP@0.5   : {m.box.map50:.3f}")
    print(f"mAP@.5:.95: {m.box.map:.3f}")

    # Per-image count check at a fixed confidence.
    cfg = yaml.safe_load(Path(args.data).read_text())
    val_dir = Path(cfg["path"]) / cfg["val"]
    label_dir = val_dir.parent.parent / "labels" / val_dir.name
    imgs = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in IMG_EXT)

    rows = []
    results = model.predict(
        source=[str(p) for p in imgs], imgsz=args.imgsz, conf=args.conf,
        device=0, stream=True, verbose=False,
    )
    for r in results:
        p = Path(r.path)
        lf = label_dir / (p.stem + ".txt")
        truth = sum(1 for line in lf.read_text().splitlines() if line.strip()) if lf.exists() else 0
        pred = len(r.boxes)
        rows.append((p.name, truth, pred, pred - truth))

    out = Path("runs/eval") / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_count", "predicted_count", "difference"])
        w.writerows(rows)

    rows.sort(key=lambda r: abs(r[3]), reverse=True)
    print(f"\n=== {args.worst} images with the biggest count error (conf {args.conf}) ===")
    for name, truth, pred, diff in rows[: args.worst]:
        print(f"  {name}: true {truth}, predicted {pred} ({diff:+d})")
        res = model.predict(str(val_dir / name), imgsz=args.imgsz, conf=args.conf, device=0, verbose=False)[0]
        cv2.imwrite(str(out / f"worst_{Path(name).stem}.jpg"), res.plot())

    print(f"\nSaved counts.csv and worst-case images in {out}")


if __name__ == "__main__":
    main()
