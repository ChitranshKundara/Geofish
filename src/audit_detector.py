"""Check that the detector responds to fish and not to background.

1. Side-by-side ground-truth vs predicted boxes on test images.
2. False-positive audit: run on empty test frames, count phantom boxes.

Usage
-----
python src/audit_detector.py --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "detection"
OUT = ROOT / "outputs" / "detector_metrics"
W = ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--sample", type=int, default=6)
    return p.parse_args()


def draw(img, boxes, color, confs=None):
    h, w = img.shape[:2]
    for i, (cx, cy, bw, bh) in enumerate(boxes):
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if confs:
            cv2.putText(img, f"{confs[i]:.2f}", (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(W))
    labelled = [p for p in sorted((DATA / "test" / "images").glob("*.jpg"))[:400]
                if (DATA / "test" / "labels" / f"{p.stem}.txt").stat().st_size > 0][: args.sample]
    empties = [p for p in sorted((DATA / "test" / "images").glob("*.jpg"))
               if (DATA / "test" / "labels" / f"{p.stem}.txt").stat().st_size == 0][:50]

    tiles = []
    for p in labelled:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = [list(map(float, l.split()))[1:] for l in
              (DATA / "test" / "labels" / f"{p.stem}.txt").read_text().splitlines()]
        res = model.predict(str(p), conf=args.conf, device=args.device, verbose=False)[0]
        pr, cf = [], []
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            pr.append([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h])
            cf.append(float(b.conf))
        left = draw(img.copy(), gt, (0, 255, 0))
        right = draw(img.copy(), pr, (255, 0, 0), cf)
        pair = cv2.hconcat([cv2.resize(left, (640, 360)), cv2.resize(right, (640, 360))])
        cv2.rectangle(pair, (0, 0), (pair.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(pair, f"{p.name} GT:{len(gt)} green | PRED:{len(pr)} blue",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(pair)
    sheet = cv2.vconcat(tiles)
    cv2.imwrite(str(OUT / "pred_vs_gt.jpg"), sheet)

    fp = 0
    for p in empties:
        r = model.predict(str(p), conf=args.conf, device=args.device, verbose=False)[0]
        fp += len(r.boxes)
    audit = {"empty_frames": len(empties),
             "phantom_boxes": fp,
             "fp_per_empty_frame": round(fp / max(len(empties), 1), 3)}
    (OUT / "background_audit.json").write_text(json.dumps(audit, indent=2))
    print("pred_vs_gt:", OUT / "pred_vs_gt.jpg")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
