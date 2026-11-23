from pathlib import Path
from collections import Counter
from PIL import Image

raw = Path("data/raw")
files = sorted(p for p in raw.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
others = [p.name for p in raw.iterdir() if p not in files]

print("images:", len(files))
if others:
    print("not jpg/png (convert or remove):", others)

scenes = Counter(p.name.split("_")[0] for p in files)
for scene, n in sorted(scenes.items()):
    print(scene, n)

for p in files:
    with Image.open(p) as im:
        w, h = im.size
        orientation = im.getexif().get(274, 1)
        mp = w * h / 1e6
        problems = []
        if orientation != 1:
            problems.append(f"EXIF rotation flag {orientation}")
        if mp > 12.5:
            problems.append("over 12 MP")
        if problems:
            print(p.name, w, h, f"{mp:.1f} MP", problems)