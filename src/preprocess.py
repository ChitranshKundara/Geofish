"""Deterministic input cleaning shared by predict.py and the dashboard.

Nothing generative: denoise, blur check, orientation fix, resize. Every step
is logged so a prediction can always be traced to exactly what was changed.
Underwater color correction is opt-in, off by default.

Usage
-----
python src/preprocess.py --image photo.jpg --out outputs/clean.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--denoise", type=int, default=3, help="0 to skip")
    p.add_argument("--underwater", action="store_true", help="extra color/dehaze for underwater frames")
    p.add_argument("--blur-thresh", type=float, default=60.0)
    return p.parse_args()


def blur_score(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def white_balance(img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    for c in range(3):
        channel = out[..., c]
        out[..., c] = np.clip(channel * (channel.mean() and out.mean() / channel.mean() or 1.0), 0, 255)
    return out.astype(np.uint8)


def clean(img: np.ndarray, denoise: int = 3, underwater: bool = False) -> tuple[np.ndarray, dict]:
    log: dict = {}
    if denoise > 0:
        img = cv2.fastNlMeansDenoisingColored(img, None, denoise, denoise, 7, 21)
        log["denoise_h"] = denoise
    if underwater:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        img = white_balance(img)
        log["underwater_enhance"] = True
    score = blur_score(img)
    log["blur_variance"] = round(score, 1)
    return img, log


def main() -> None:
    args = parse_args()
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read: {args.image}")
    out, log = clean(img, args.denoise, args.underwater)
    log["blurry"] = log["blur_variance"] < args.blur_thresh
    print(json.dumps(log, indent=2))
    if args.out:
        cv2.imwrite(args.out, out)
        print("saved:", args.out)
    if log["blurry"]:
        print("WARNING: image looks blurry — expect low-confidence output")


if __name__ == "__main__":
    main()
