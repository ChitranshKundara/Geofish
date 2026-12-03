"""Measure how detection accuracy degrades on corrupted test images.

A fixed random subset of the test split is degraded with four corruption
families at three severities, and the detector is scored on each variant.
The clean subset is scored too, so the table shows accuracy loss relative to
the undamaged baseline rather than only absolute numbers.

Usage
-----
python src/evaluate_robustness.py --weights runs/detect/fish_yolov8s/weights/best.pt --sample 150
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "data" / "processed" / "detection" / "test"
OUT = ROOT / "outputs" / "robustness"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"))
    p.add_argument("--sample", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=512,
                   help="512 matches every ladder run; 640 would score a different model")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def gaussian(img: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    sigma = {1: 8, 2: 16, 3: 28}[level]
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def blur(img: np.ndarray, level: int, _rng: np.random.Generator) -> np.ndarray:
    k = {1: 5, 2: 11, 3: 19}[level]
    return cv2.GaussianBlur(img, (k, k), 0)


def dark(img: np.ndarray, level: int, _rng: np.random.Generator) -> np.ndarray:
    gamma = {1: 0.8, 2: 0.55, 3: 0.35}[level]
    table = (np.linspace(0, 1, 256) ** gamma) * 255
    return cv2.LUT(img, table.astype(np.uint8))


def jpeg(img: np.ndarray, level: int, _rng: np.random.Generator) -> np.ndarray:
    quality = {1: 30, 2: 15, 3: 7}[level]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


CORRUPTIONS = {"gaussian": gaussian, "blur": blur, "dark": dark, "jpeg": jpeg}


def build_variant(images: list[Path], func, level: int, dest: Path, rng) -> Path:
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cv2.imwrite(str(dest / "images" / img_path.name), func(img, level, rng))
        shutil.copy2(TEST / "labels" / f"{img_path.stem}.txt", dest / "labels" / f"{img_path.stem}.txt")
    (dest / "data.yaml").write_text(
        f"path: {dest.as_posix()}\ntrain: images\nval: images\nnc: 1\nnames: ['fish']\n"
    )
    return dest / "data.yaml"


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "tmp"

    labelled = [
        p for p in sorted((TEST / "images").glob("*.jpg"))
        if (TEST / "labels" / f"{p.stem}.txt").stat().st_size > 0
    ]
    rng = random.Random(args.seed)
    sample = rng.sample(labelled, min(args.sample, len(labelled)))
    model = YOLO(args.weights)
    rows = []

    def score(tag: str, data_yaml: Path) -> None:
        res = model.val(
            data=str(data_yaml), split="val", imgsz=args.imgsz, batch=args.batch,
            conf=0.001, device=args.device, plots=False, verbose=False,
        )
        rows.append(
            {
                "variant": tag,
                # record which weights produced the row, so every result can be
                # traced to a detector and input resolution
                "model": Path(args.weights).parent.parent.name,
                "imgsz": args.imgsz,
                "precision": round(float(res.box.mp), 4),
                "recall": round(float(res.box.mr), 4),
                "map50": round(float(res.box.map50), 4),
                "map50_95": round(float(res.box.map), 4),
            }
        )
        print(tag, rows[-1])

    clean = build_variant(sample, lambda img, lvl, r: img, 0, tmp / "clean", np.random.default_rng(0))
    score("clean", clean)

    for name, func in CORRUPTIONS.items():
        for level in (1, 2, 3):
            yaml_path = build_variant(sample, func, level, tmp / f"{name}_s{level}", np.random.default_rng(0))
            score(f"{name}_s{level}", yaml_path)

    with open(OUT / "robustness.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "robustness.json").write_text(json.dumps(rows, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    print("written:", OUT)


if __name__ == "__main__":
    main()
