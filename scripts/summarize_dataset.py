"""Check the raw dataset: files, conditions, box sizes, manifest vs labels.

Run from the project root:
    python scripts/summarize_dataset.py
"""
import json
import statistics
from collections import Counter
from pathlib import Path

raw = Path("data/raw")
json_files = sorted(raw.glob("*.json"))
print("JSON files:", len(json_files))

fields = [
    "Lighting",
    "Background",
    "Screw size",
    "Screw colour",
    "Non-screw items added",
    "Camera distance bucket (cm)",
]
counts = {f: Counter() for f in fields}
sizes = Counter()
screws_per_image = []
short_side, long_side = [], []
cut_off = 0
problems = []

for jf in json_files:
    d = json.loads(jf.read_text(encoding="utf-8"))
    if not (raw / d["image"]).exists():
        problems.append(f"{jf.name}: image {d['image']} not found")
    sizes[(d["width"], d["height"])] += 1
    for f in fields:
        counts[f][d["manifest"].get(f, "?")] += 1
    screws = [o for o in d["objects"] if o["cls"] == "screw"]
    screws_per_image.append(len(screws))
    declared = int(d["manifest"].get("Screws in photo", len(screws)))
    if declared != len(screws):
        problems.append(f"{jf.name}: manifest says {declared} screws, labels have {len(screws)}")
    for o in screws:
        x1, y1, x2, y2 = o["bbox_xyxy"]
        w, h = x2 - x1, y2 - y1
        short_side.append(min(w, h))
        long_side.append(max(w, h))
        if not o.get("fully_in_frame", True):
            cut_off += 1
        if x1 < 0 or y1 < 0 or x2 > d["width"] or y2 > d["height"]:
            problems.append(f"{jf.name}: box outside image {o['bbox_xyxy']}")

print("\nImage sizes:", dict(sizes))
for f in fields:
    print(f"\n{f}:")
    for k, v in counts[f].most_common():
        print(f"  {k}: {v}")

if screws_per_image:
    print(
        "\nScrews per image: min", min(screws_per_image),
        "median", statistics.median(screws_per_image),
        "max", max(screws_per_image),
        "| images with zero screws:", screws_per_image.count(0),
    )
if short_side:
    print("Total screw boxes:", len(short_side))
    print(f"Box short side px: min {min(short_side):.0f}, median {statistics.median(short_side):.0f}, max {max(short_side):.0f}")
    print(f"Box long side px:  min {min(long_side):.0f}, median {statistics.median(long_side):.0f}, max {max(long_side):.0f}")
print("Screws not fully in frame:", cut_off)

print("\nProblems found:", len(problems))
for p in problems[:20]:
    print(" ", p)
