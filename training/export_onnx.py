"""Export trained weights to ONNX and copy the result to models/screw.onnx.

Run from the project root:
    python training/export_onnx.py --weights runs/detect/baseline/weights/best.pt

The export input size is fixed. The app reads it from the model file, so
export with the same --imgsz you trained with (or deliberately a different one).
The first export may download the small `onnx` packages, so it needs internet.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="models/screw.onnx")
    args = ap.parse_args()

    exported = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out)

    size_mb = out.stat().st_size / 1e6
    print(f"\nSaved {out}  ({size_mb:.1f} MB, limit 25 MB)  input size {args.imgsz}x{args.imgsz}")
    if size_mb > 25:
        print("WARNING: the model file is over the 25 MB limit.")
    print("Open the file in Netron (netron.app) to check the output shape.")


if __name__ == "__main__":
    main()
