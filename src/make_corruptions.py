"""Build corrupted copies of a sample of the detection test set.

The detector is trained on clean images, so degrading the test images shows
how much accuracy is lost when the water is murky, the camera is shaky or
the light is poor. Four corruption families are applied at three severities:

    gaussian  additive sensor noise
    blur      motion/defocus blur
    dark      underexposure
    jpeg      heavy compression artefacts

Each variant gets its own folder and data.yaml so Ultralytics can validate
on it directly.

Usage
-----
python src/make_corruptions.py --sample 150
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "data" / "processed" / "detection" / "test"
OUT = ROOT / "data" / "processed" / "detection" / "corrupted"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=150, help="images per variant")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def gaussian(img: np.ndarray, severity: int) -> np.ndarray:
    sigma = (8, 18, 30)[severity - 1]
    noise = np.random.default_rng(0).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, severity: int) -> np.ndarray:
    size = (5, 11, 19)[severity - 1]
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0 / size  # horizontal motion blur
    return cv2.filter2D(img, -1, kernel)


def dark(img: np.ndarray, severity: int) -> np.ndarray:
    factor = (0.6, 0.4, 0.25)[severity - 1]
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, severity: int) -> np.ndarray:
    quality = (30, 15, 7)[severity - 1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


CORRUPTIONS = {"gaussian": gaussian, "blur": blur, "dark": dark, "jpeg": jpeg}


def main() -> None:
    args = parse_args()
    # Do not wipe existing output: the script is resume-safe. Stale trees are
# removed manually.
    OUT.mkdir(parents=True, exist_ok=True)

    images = sorted((TEST / "images").glob("*.jpg"))
    rng = random.Random(args.seed)
    sample = rng.sample(images, min(args.sample, len(images)))

    for name, func in CORRUPTIONS.items():
        for severity in (1, 2, 3):
            variant = OUT / f"{name}_s{severity}"
            (variant / "images").mkdir(parents=True, exist_ok=True)
            (variant / "labels").mkdir(parents=True, exist_ok=True)
            for img_path in sample:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                cv2.imwrite(str(variant / "images" / img_path.name), func(img, severity))
                shutil.copy2(
                    TEST / "labels" / f"{img_path.stem}.txt",
                    variant / "labels" / f"{img_path.stem}.txt",
                )
            (variant / "data.yaml").write_text(
                "\n".join(
                    [
                        f"path: {variant.as_posix()}",
                        "train: images",
                        "val: images",
                        "nc: 1",
                        "names: ['fish']",
                    ]
                )
                + "\n"
            )
            print(f"{variant.name}: {len(sample)} images")
    print("written:", OUT)


if __name__ == "__main__":
    main()
