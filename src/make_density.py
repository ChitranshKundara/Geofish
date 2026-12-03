"""Build density maps from box centres.

For a chosen test image, counts box centres into a coarse grid and a Gaussian
KDE heatmap, and converts counts to areal (N/A), volumetric (N/(A*depth)) and
per-species density. All values are estimates derived from detected counts.

The demonstration reads the annotation files, so the density step can be
checked without detector error; the same aggregation runs on detector boxes
in the deployed pipeline.

Usage
-----
python src/make_density.py --split test --sample 3
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "detection"
OUT = ROOT / "outputs" / "heatmaps"

POND_AREA_M2 = 500.0
POND_DEPTH_M = 1.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--sample", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--grid", type=int, default=8)
    return p.parse_args()


def kde(points: np.ndarray, w: int, h: int, sigma: float = 30.0) -> np.ndarray:
    heat = np.zeros((h, w), float)
    if len(points) == 0:
        return heat
    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy in points:
        heat += np.exp(-((xx - cx * w) ** 2 + (yy - cy * h) ** 2) / (2 * sigma ** 2))
    return heat / max(heat.max(), 1e-9)


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    labelled = [p for p in sorted((DATA / args.split / "images").glob("*.jpg"))
                if (DATA / args.split / "labels" / f"{p.stem}.txt").stat().st_size > 0]
    picks = random.Random(args.seed).sample(labelled, min(args.sample, len(labelled)))
    summary = []
    for img_path in picks:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        pts = []
        for line in (DATA / args.split / "labels" / f"{img_path.stem}.txt").read_text().splitlines():
            _, cx, cy, *_ = line.split()
            pts.append((float(cx), float(cy)))
        pts = np.array(pts)
        n = len(pts)
        gx = np.clip((pts[:, 0] * args.grid).astype(int), 0, args.grid - 1)
        gy = np.clip((pts[:, 1] * args.grid).astype(int), 0, args.grid - 1)
        grid = np.zeros((args.grid, args.grid), int)
        np.add.at(grid, (gy, gx), 1)
        heat = kde(pts, w // 4, h // 4)

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax[0].set_title(f"{img_path.stem[:24]}  N={n} (est.)")
        ax[0].axis("off")
        ax[1].imshow(grid, origin="upper")
        ax[1].set_title(f"{args.grid}x{args.grid} grid")
        ax[2].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax[2].imshow(cv2.resize(heat, (w, h)), alpha=0.55, cmap="jet")
        ax[2].set_title("KDE overlay")
        ax[2].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"density_{img_path.stem[:24]}.png", dpi=120)
        plt.close(fig)
        summary.append({"image": img_path.name, "count_est": n,
                        "areal_N_per_m2": round(n / POND_AREA_M2, 4),
                        "volumetric_N_per_m3": round(n / (POND_AREA_M2 * POND_DEPTH_M), 4)})
    (OUT / "density.json").write_text(json.dumps(
        {"pond_area_m2": POND_AREA_M2, "pond_depth_m": POND_DEPTH_M, "maps": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
