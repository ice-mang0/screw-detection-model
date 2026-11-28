"""Web app: upload images, run the ONNX model, return detections as JSON.

Run locally from the project root:
    uvicorn app.main:app --port 8000

Only screws are counted. Pile boxes are hidden unless SHOW_PILES=1 is set; even
then they are drawn in another colour and never counted as screws.
"""
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .inference import ScrewDetector

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "screw.onnx"))
THREADS = int(os.getenv("THREADS", "2"))
CONF = float(os.getenv("CONF", "0.48"))
IOU = float(os.getenv("IOU", "0.7"))
SHOW_PILES = os.getenv("SHOW_PILES", "0") == "1"

cv2.setNumThreads(THREADS)
detector = ScrewDetector(MODEL_PATH, conf=CONF, iou=IOU, threads=THREADS)
detector.detect(np.zeros((640, 640, 3), np.uint8))   # warm-up so the first upload is not slow
lock = threading.Lock()                               # one image at a time keeps timings honest

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Screw detector")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def is_screw(det):
    return det["cls"].lower().startswith("screw")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/detect")
def detect(file: UploadFile = File(...)):
    with lock:
        t0 = time.perf_counter()
        data = file.file.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        del data
        if img is None:
            raise HTTPException(status_code=400, detail=f"Could not read image: {file.filename}")
        decode_ms = (time.perf_counter() - t0) * 1000
        dets, timing = detector.detect(img)
        total_ms = (time.perf_counter() - t0) * 1000
        h, w = img.shape[:2]

    count = sum(1 for d in dets if is_screw(d))
    if not SHOW_PILES:
        dets = [d for d in dets if is_screw(d)]

    return {
        "name": file.filename,
        "width": w,
        "height": h,
        "count": count,
        "detections": dets,
        "time_ms": round(total_ms, 1),   # end to end: read + decode + preprocess + model + postprocess
        "breakdown": {"decode_ms": round(decode_ms, 1), **{k: round(v, 1) for k, v in timing.items()}},
    }
