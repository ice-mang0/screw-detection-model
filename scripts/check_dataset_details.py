"""Deeper look at the rendered dataset: object classes, JSON fields, tiny boxes.

Save as scripts/check_dataset_details.py and run from the project root:
    python scripts/check_dataset_details.py
"""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path("data/raw")
SCALE_640 = 640 / 1920   # how much a 1920 px wide render shrinks at imgsz 640

cls_total = Counter()
cls_by_type = defaultdict(Counter)
top_keys, obj_keys, manifest_keys = set(), set(), set()
short_all = []
by_bucket = defaultdict(list)

for jf in sorted(RAW.glob("*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    top_keys |= set(d.keys())
    manifest_keys |= set(d["manifest"].keys())
    ntype = d["manifest"].get("Non-screw items added", "?")
    bucket = d["manifest"].get("Camera distance bucket (cm)", "?")
    for o in d["objects"]:
        obj_keys |= set(o.keys())
        cls_total[o["cls"]] += 1
        cls_by_type[ntype][o["cls"]] += 1
        if o["cls"] == "screw":
            x1, y1, x2, y2 = o["bbox_xyxy"]
            s = min(x2 - x1, y2 - y1)
            short_all.append(s)
            by_bucket[bucket].append(s)

print("Object classes (all images):", dict(cls_total))
print("\nClasses per 'Non-screw items added' group:")
for t, c in sorted(cls_by_type.items()):
    print(f"  {t}: {dict(c)}")

print("\nTop-level JSON keys:", sorted(top_keys))
print("Manifest keys:", sorted(manifest_keys))
print("Object keys:", sorted(obj_keys))

n = len(short_all)
print(f"\nScrew boxes ({n} total), short side in the 1920 px image (and at imgsz 640):")
for limit in (12, 15, 20, 25, 30):
    k = sum(1 for s in short_all if s < limit)
    print(f"  under {limit:2d} px (about {limit * SCALE_640:4.1f} px at 640): {k:5d} boxes ({100 * k / n:.1f}%)")

print("\nBy camera distance bucket, short side in px: min / median")
for b, v in sorted(by_bucket.items()):
    print(f"  {b}: {min(v):.0f} / {statistics.median(v):.0f}   ({len(v)} boxes)")
