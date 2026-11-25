"""Convert the Blender JSON labels into YOLO .txt label files (screws only).

Run from the project root:
    python scripts/convert_labels.py

Input : data/raw/*.json
Output: data/converted/labels/<image name>.txt
Nuts and other objects get no box. Images with no screws get an EMPTY .txt
file, which tells YOLO "this image contains no screws".
"""
import json
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/converted/labels")
OUT.mkdir(parents=True, exist_ok=True)

n_files = 0
n_boxes = 0
for jf in sorted(RAW.glob("*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    W, H = d["width"], d["height"]
    lines = []
    for o in d["objects"]:
        if o["cls"] != "screw":
            continue
        x1, y1, x2, y2 = o["bbox_xyxy"]
        x1, x2 = max(0, x1), min(W, x2)   # clip to the image
        y1, y2 = max(0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        w, h = (x2 - x1) / W, (y2 - y1) / H
        lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    out_file = OUT / (Path(d["image"]).stem + ".txt")
    out_file.write_text("\n".join(lines) + ("\n" if lines else ""))
    n_files += 1
    n_boxes += len(lines)

print(f"done: {n_files} label files, {n_boxes} screw boxes -> {OUT}")
