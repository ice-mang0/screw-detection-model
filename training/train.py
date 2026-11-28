"""Fine-tune YOLO nano on data/dataset.

Run from the project root:
    python training/train.py --name baseline
    python training/train.py --name imgsz960 --imgsz 960 --batch 8 --cache ram

Results (weights, curves, sample images) are saved under runs/detect/<name>/.
The best weights are runs/detect/<name>/weights/best.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights to start from")
    ap.add_argument("--data", default="data/dataset/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16, help="lower this if the GPU runs out of memory")
    ap.add_argument("--workers", type=int, default=2, help="data-loading processes (Windows can crash with more)")
    ap.add_argument("--cache", default="", choices=["", "ram", "disk"],
                    help="cache resized images; 'ram' makes epochs much faster with big phone photos")
    ap.add_argument("--name", default="baseline")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=0,
        workers=args.workers,
        cache=args.cache or False,
        name=args.name,
    )


# This guard is required on Windows, otherwise the data loader workers crash.
if __name__ == "__main__":
    main()
