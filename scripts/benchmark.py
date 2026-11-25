"""Latency and peak-memory benchmark over a folder of images.

Run from the project root (uses your own CPU, no Docker limits):
    python scripts/benchmark.py data/dataset/images/val

Run inside the container with the reviewer's limits (PowerShell):
    docker run --rm --cpus=2 --memory=1g --memory-swap=1g --network=none `
      -v "${PWD}/scripts:/srv/scripts" -v "${PWD}/data/dataset/images/val:/bench" `
      submission python scripts/benchmark.py /bench

Time per image = read + decode + preprocess + model + postprocess, the first
image is excluded as warm-up. Peak memory here is this Python process only;
`docker stats` shows the whole container and is the number to report.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.inference import ScrewDetector  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def peak_mem_mb():
    try:
        import resource  # Linux: ru_maxrss is in KB
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        try:
            import psutil  # Windows: pip install psutil
            return psutil.Process().memory_info().peak_wset / 1024 ** 2
        except Exception:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default=str(ROOT / "models" / "screw.onnx"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0, help="only use the first N images")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if args.limit:
        files = files[: args.limit]
    if len(files) < 2:
        raise SystemExit("Need at least 2 images (the first one is excluded as warm-up).")

    cv2.setNumThreads(args.threads)
    detector = ScrewDetector(args.model, conf=args.conf, threads=args.threads)

    totals, parts, counts = [], [], []
    for p in files:
        t0 = time.perf_counter()
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        dets, timing = detector.detect(img)
        t2 = time.perf_counter()
        totals.append((t2 - t0) * 1000)
        parts.append({"decode_ms": (t1 - t0) * 1000, **timing})
        counts.append(len(dets))

    t = totals[1:]
    p95 = sorted(t)[int(0.95 * (len(t) - 1))]
    print(f"images: {len(files)} (first excluded from stats)")
    print(f"average : {statistics.mean(t):7.1f} ms   (limit 500)")
    print(f"median  : {statistics.median(t):7.1f} ms")
    print(f"p95     : {p95:7.1f} ms")
    print(f"slowest : {max(t):7.1f} ms")
    for key in ("decode_ms", "preprocess_ms", "model_ms", "postprocess_ms"):
        print(f"  {key:15s} avg {statistics.mean(x[key] for x in parts[1:]):7.1f} ms")
    print(f"avg detections per image: {statistics.mean(counts):.1f}")
    mem = peak_mem_mb()
    print(f"peak memory (this process): {mem:.0f} MB" if mem else "peak memory: install psutil to measure on Windows")
    print(f"model file: {Path(args.model).stat().st_size / 1e6:.1f} MB (limit 25)")


if __name__ == "__main__":
    main()
