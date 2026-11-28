"""Evaluate trained weights on the validation set and find the worst images.

Run from the project root (use YOUR run folder name):
    python training/evaluate.py --weights runs/detect/<run name>/weights/best.pt

Prints precision, recall, mAP@0.5 and mAP@0.5:0.95 for the SCREW class, then
writes runs/eval/<name>/counts.csv (true vs predicted screw count per image) and
saves annotated copies of the images where the count is most wrong. Those are
good failure-case candidates for the write-up, but a correct count can still
hide wrong boxes, so look at the images too.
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
    ap.add_argument("--imgsz", type=int, default=640, help="use the size the model was trained at")
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for the count check and saved images")
    ap.add_argument("--worst", type=int, default=10, help="how many worst images to save")
    ap.add_argument("--name", default="eval")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names                                   # {0: 'screw', 1: 'pile'}
    screw_id = next((i for i, n in names.items() if str(n).lower().startswith("screw")), 0)

    m = model.val(data=args.data, imgsz=args.imgsz, split="val", device=0, plots=True, name=args.name)
    present = list(m.box.ap_class_index)
    print("\n=== Validation metrics (screw class) ===")
    if screw_id in present:
        p, r, ap50, ap5095 = m.box.class_result(present.index(screw_id))
        print(f"precision : {p:.3f}")
        print(f"recall    : {r:.3f}")
        print(f"mAP@0.5   : {ap50:.3f}")
        print(f"mAP@.5:.95: {ap5095:.3f}")
    else:
        print("No screw boxes in the validation set, check your split.")
    if len(names) > 1:
        print(f"(all-class mean mAP@0.5 {m.box.map50:.3f} mixes in the other classes, do not report it)")

    # Per-image screw count check at a fixed confidence.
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
        truth = 0
        if lf.exists():
            truth = sum(1 for line in lf.read_text().splitlines()
                        if line.split() and line.split()[0] == str(screw_id))
        pred = int((r.boxes.cls == screw_id).sum().item())
        rows.append((p.name, truth, pred, pred - truth))

    out = Path("runs/eval") / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_screws", "predicted_screws", "difference"])
        w.writerows(rows)

    rows.sort(key=lambda r: abs(r[3]), reverse=True)
    print(f"\n=== {args.worst} images with the biggest screw-count error (conf {args.conf}) ===")
    for name, truth, pred, diff in rows[: args.worst]:
        print(f"  {name}: true {truth}, predicted {pred} ({diff:+d})")
        res = model.predict(str(val_dir / name), imgsz=args.imgsz, conf=args.conf, device=0, verbose=False)[0]
        cv2.imwrite(str(out / f"worst_{Path(name).stem}.jpg"), res.plot())

    print(f"\nSaved counts.csv and worst-case images in {out}")


if __name__ == "__main__":
    main()
