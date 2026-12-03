"""Score a trained detector on the held-out test split.

Reports precision, recall, F1, mAP@50 and mAP@50-95.
Ultralytics also writes the PR curve, confusion matrix and per-image plots
next to the run, which are used directly in the report.

Usage
-----
python src/evaluate_detector.py --weights runs/detect/fish_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "detection" / "data.yaml"
OUT = ROOT / "outputs" / "detection"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=512,
                   help="512 matches every ladder run; 640 would score a different model")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.001, help="low threshold so mAP is not truncated")
    p.add_argument("--device", default="0")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.val(
        data=str(DATA),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        device=args.device,
        project=str(OUT),
        name=f"eval_{args.split}",
        exist_ok=True,
        plots=True,
        workers=0,
    )

    p, r = float(results.box.mp), float(results.box.mr)
    metrics = {
        "split": args.split,
        "images": len(results.speed) and None,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "map50": round(float(results.box.map50), 4),
        "map50_95": round(float(results.box.map), 4),
    }
    metrics.pop("images")

    # one file per run: three seeds writing metrics_test.json would keep only the last
    run = Path(args.weights).parent.parent.name
    (OUT / f"metrics_{run}_{args.split}.json").write_text(json.dumps(metrics, indent=2))
    print(run, json.dumps(metrics))


if __name__ == "__main__":
    main()
