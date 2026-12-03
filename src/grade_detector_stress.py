"""Grade the detector on the frozen hand-boxed stress set.

Hit = predicted box with IoU >= 0.5 over a ground-truth fish.
Reports per-image hits, misses and false alarms plus a visual sheet.
The stress set is fixed, so every detector is measured on the same images.

Usage
-----
python src/grade_detector_stress.py --device 0 --weights runs/detect/fish_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
STRESS = ROOT / "data" / "raw" / "detector_stress"
OUT = ROOT / "outputs" / "detector_metrics"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"))
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.25)
    return p.parse_args()


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.loads((STRESS / "gt.json").read_text())
    model = YOLO(args.weights)
    rows, tiles = [], []
    for name, boxes in gt.items():
        img = cv2.imread(str(STRESS / name))
        h, w = img.shape[:2]
        g = [[x1 * w, y1 * h, x2 * w, y2 * h] for x1, y1, x2, y2 in boxes]
        res = model.predict(str(STRESS / name), conf=args.conf, device=args.device, verbose=False)[0]
        pr = [list(map(float, b.xyxy[0].tolist())) + [float(b.conf)] for b in res.boxes]
        hits, used = 0, set()
        for gb in g:
            best, bi = 0.0, -1
            for i, pb in enumerate(pr):
                if i in used:
                    continue
                v = iou(gb, pb[:4])
                if v > best:
                    best, bi = v, i
            if best >= 0.5:
                hits += 1
                used.add(bi)
        fa = len(pr) - len(used)
        rows.append({"image": name, "gt": len(g), "hits": hits, "false_alarms": fa,
                     "verdict": "PASS" if hits == len(g) and fa == 0 else "FAIL"})
        for x1, y1, x2, y2 in g:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        for x1, y1, x2, y2, c in pr:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(img, f"{c:.2f}", (int(x1), max(int(y1) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        img = cv2.resize(img, (480, 360))
        cv2.rectangle(img, (0, 0), (480, 24), (0, 0, 0), -1)
        v = next(r for r in rows if r["image"] == name)["verdict"]
        cv2.putText(img, f"{name} {v} hit {hits}/{len(g)} FA {fa}", (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if v == "PASS" else (0, 0, 255), 1)
        tiles.append(img)
    (OUT / "stress_grade.json").write_text(json.dumps(rows, indent=2))
    cv2.imwrite(str(OUT / "stress_grade.jpg"), cv2.vconcat(tiles))
    for r in rows:
        print(f"{r['image']:22s} {r['verdict']:4s} hits {r['hits']}/{r['gt']} FA {r['false_alarms']}")
    print("PASS", sum(r["verdict"] == "PASS" for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
