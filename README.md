# Screw detector

A web app that finds metal machine screws in photos. A fine-tuned YOLO11n detector, exported to ONNX, runs on the CPU with ONNX Runtime inside a Docker image. Everything the app needs, weights included, is in the image. It makes no network calls and downloads nothing at startup.

## Build and run

```
docker build --platform linux/arm64 -t submission .
docker run --rm -p 8000:8000 \
  --cpus=2 --memory=1g --memory-swap=1g --network=none \
  submission
```

Open http://localhost:8000 and upload one or more JPEG or PNG images (up to 12 MP). For each image the page shows the boxes with their confidence, the screw count and the inference time in ms. With several images it also shows the average time, excluding the first image. Click an image to enlarge it.

Testing note: on my Windows Docker Desktop setup the page was not reachable from the browser when `--network=none` was combined with `-p 8000:8000`. Without `--network=none` (same CPU and memory limits) it loads at http://localhost:8000. I verified the offline start separately: the container starts with `--network=none` and `docker exec <container> python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/api/health').read())"` returns `{"status":"ok"}`. Delete this note if it does not apply to your setup.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `CONF` | 0.48 | Minimum confidence to show a box (the F1 peak on my validation set) |
| `IOU` | 0.7 | Overlap above which duplicate boxes are merged |
| `THREADS` | 2 | CPU threads for inference |

## Repository layout

| Path | Contents |
|---|---|
| `Dockerfile`, `requirements.txt` | Image build (runtime packages only, no PyTorch) |
| `app/` | FastAPI app, ONNX inference code and the web page |
| `models/screw.onnx` | The exact weights the app loads (10.9 MB, committed directly in this repo) |
| `training/` | `train.py`, `evaluate.py`, `export_onnx.py` |
| `scripts/split_real.py` | Builds the train and validation folders from the Roboflow export |
| `docs/` | `labeling_rules.md` and example failure images |
| `requirements-train.txt` | Training-only packages |

## Retrain

Needs Python 3.11 and an NVIDIA GPU. Install PyTorch with CUDA from pytorch.org first, then `pip install -r requirements-train.txt`.

1. **Dataset.** Download it from (https://drive.google.com/file/d/1pxQHkTCJaUpj8LKOrYXt01pyUTa6mAcx/view?usp=drive_link) and unzip it to `data/roboflow_export/` (YOLO format, original resolution, class `screw`).
2. **Split.** The last 20% of photos by file name become validation:
   `python scripts/split_real.py --export data/roboflow_export --val-fraction 0.2`
3. **Held-out run (used for the reported results):**
   ```
   python training/train.py --name real960 --imgsz 960 --batch 8 --cache ram
   python training/evaluate.py --weights runs/detect/real960/weights/best.pt --imgsz 960
   ```
4. **Final model (trained on all photos, this is the shipped one).** Create `data/dataset/data_all.yaml`:
   ```
   path: <absolute path to>/data/dataset
   train:
     - images/train
     - images/val
   val: images/val
   names:
     0: screw
   ```
   then run:
   ```
   python training/train.py --data data/dataset/data_all.yaml --name final960 --imgsz 960 --batch 8 --cache ram
   python training/export_onnx.py --weights runs/detect/final960/weights/last.pt --imgsz 960
   ```
   The export writes `models/screw.onnx`. Metrics printed by this run are on images the model trained on, so they are not reported.
5. Rebuild the Docker image.

## Model and license

- Model: Ultralytics YOLO11n, fine-tuned from the COCO-pretrained `yolo11n.pt` (Ultralytics 8.4.216).
- License: Ultralytics YOLO is released under AGPL-3.0. The fine-tuned weights in `models/` are derived from it. At runtime the app uses only ONNX Runtime, OpenCV, NumPy and FastAPI.

## Data

- Own photos only, taken with a phone: 151 images, one class (`screw`), 4,251 boxes. Labeling rules are in `docs/labeling_rules.md`. Dataset download: https://drive.google.com/file/d/1pxQHkTCJaUpj8LKOrYXt01pyUTa6mAcx/view?usp=drive_link .

## Tools used

 Claude (Anthropic) assisted with planning, writing the scripts and the app, and debugging. Roboflow's AI-assisted labeling drafted the box labels. See `WRITEUP.md` for how they were reviewed.
