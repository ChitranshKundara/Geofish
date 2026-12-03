"""Train the fish detector (YOLOv8s, COCO-pretrained) on the merged dataset.

Defaults are tuned for a 4 GB GPU: 640 px input, batch 8, AMP on and
cached-free loading. Pass --device cpu for a slow test run.

Usage
-----
python src/train_detector.py --device 0
python src/train_detector.py --device cpu --epochs 2 --batch 4 --imgsz 320
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "detection" / "data.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8s.pt", help="starting weights")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0", help="0 for the first GPU, cpu for CPU")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15, help="early-stopping patience")
    p.add_argument("--name", default="fish_yolov8s")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="resume from runs/detect/<name>/weights/last.pt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device != "cpu":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available; run with --device cpu")
        print("GPU:", torch.cuda.get_device_name(0))

    if args.resume:
        last = ROOT / "runs" / "detect" / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"nothing to resume: {last} missing")
        YOLO(str(last)).train(resume=True)
        return

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        amp=args.device != "cpu",
        cos_lr=True,
        close_mosaic=10,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    metrics = {
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
    }
    p, r = metrics["precision"], metrics["recall"]
    metrics["f1"] = 2 * p * r / (p + r) if p + r else 0.0

    out = ROOT / "runs" / "detect" / args.name / "final_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print("final metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
