"""Put every classification image on the same gray background.

Uses rembg with the u2net model to cut the fish out, then composites it onto
uniform mid-gray. This removes the background shortcut (each source class was
photographed on its own surface), so the classifier must learn the fish.
Deterministic per image: safe to apply to train, val and test alike.

Usage
-----
python src/normalize_backgrounds.py
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
from rembg import new_session, remove

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "classification"
OUT = ROOT / "data" / "processed" / "classification_norm"
GRAY = 128


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(SRC))
    p.add_argument("--dst", default=str(OUT))
    return p.parse_args()


def clean_dir(path: Path) -> None:
    if not path.exists():
        return
    for attempt in range(6):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(0.5 * (attempt + 1))
    for p in sorted(path.rglob("*"), reverse=True):
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
        except OSError:
            pass


def main() -> None:
    args = parse_args()
    src, out = Path(args.src), Path(args.dst)
    # Do not wipe this directory: resuming depends on existing outputs.
    # Stale trees are removed explicitly, never implicitly.
    out.mkdir(parents=True, exist_ok=True)
    session = new_session("u2net")
    done, failed = 0, []
    todo = [p for p in sorted(src.rglob("*"))
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
            and p.name not in {"classes.json", "manifest.csv"}]
    print(f"images to normalize: {len(todo)}", flush=True)
    for img_path in todo:
        dst = out / img_path.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            done += 1
            continue
        try:
            img = cv2.imread(str(img_path))
            cut = remove(PIL.Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), session=session)
            alpha = np.array(cut)[..., 3].astype(np.float32) / 255.0
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0)[..., None]
            comp = (np.array(cut)[..., :3] * alpha + GRAY * (1 - alpha)).astype(np.uint8)
            cv2.imwrite(str(dst), cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
        except Exception as e:  # keep going; report at the end
            failed.append((str(img_path), repr(e)[:120]))
    for name in ("classes.json", "manifest.csv"):
        s = src / name
        if s.exists():
            shutil.copy2(s, out / name)
    print(f"normalized={done} failed={len(failed)} -> {out}")
    for path, err in failed:
        print("FAILED", path, err)


if __name__ == "__main__":
    main()
