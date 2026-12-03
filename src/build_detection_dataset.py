"""Build the merged single-class fish detection dataset.

Sources
-------
BrackishMOT : underwater frames with fish bounding boxes, official
              train/test split by sequence (no frame leakage).
Aquarium    : Roboflow CC BY 4.0 aquarium photos with 7 object classes;
              only the "fish" class is kept and every other box dropped.

Output
------
data/processed/detection/{train,val,test}/images|labels  (class 0 = fish)
data/processed/detection/data.yaml
data/processed/detection/stats.json

Images are hard-linked when the filesystem allows it, so the merged tree
costs almost no extra disk space.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "detection"
OUT = ROOT / "data" / "processed" / "detection"

FISH_CLASS = 0
AQUARIUM_FISH_ID = 0  # aquarium data.yaml: ['fish', 'jellyfish', ...]
BRACKISH_FRAME_STRIDE = 3  # consecutive video frames are near duplicates
EMPTY_FRAME_RATE = 0.10  # share of background frames kept as hard negatives
VAL_SEQUENCE_EVERY = 9  # every 9th BrackishMOT train sequence becomes validation


def link_or_copy(src: Path, dst: Path, attempts: int = 6) -> None:
    """Link when possible; copy as a fallback because file locks can be temporary."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    for attempt in range(attempts):
        try:
            os.link(src, dst)
            return
        except FileExistsError:
            return
        except OSError:
            try:
                shutil.copy2(src, dst)
                return
            except OSError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))


def filter_label(src: Path, keep_id: int) -> list[str]:
    """Return the rows of one class, renumbered to class 0 and clipped to frame."""
    rows: list[str] = []
    for line in src.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != keep_id:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        if w <= 0 or h <= 0:
            continue
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            continue
        rows.append(
            f"{FISH_CLASS} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
            f"{x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return rows


def add_sample(img: Path, rows: list[str], split: str, name: str, stats: dict, source: str) -> None:
    link_or_copy(img, OUT / split / "images" / f"{name}.jpg")
    lbl = OUT / split / "labels" / f"{name}.txt"
    lbl.parent.mkdir(parents=True, exist_ok=True)
    lbl.write_text("\n".join(rows))
    stats[source]["images"] += 1
    stats[source]["boxes"] += len(rows)
    stats[source]["background"] += 0 if rows else 1


def add_brackishmot(stats: dict) -> None:
    src = RAW / "brackishmot_yolo"
    for split in ("train", "test"):
        seq_dirs = sorted(p for p in (src / split / "images").iterdir() if p.is_dir())
        for idx, seq_dir in enumerate(seq_dirs):
            if split == "train":
                dst_split = "val" if idx % VAL_SEQUENCE_EVERY == VAL_SEQUENCE_EVERY - 1 else "train"
            else:
                dst_split = "test"
            for img in sorted(seq_dir.glob("*.jpg")):
                lbl = src / split / "labels" / seq_dir.name / f"{img.stem}.txt"
                rows = filter_label(lbl, FISH_CLASS) if lbl.is_file() else []
                frame_no = int(img.stem)
                if rows:
                    if frame_no % BRACKISH_FRAME_STRIDE:
                        continue
                elif zlib.crc32(f"{seq_dir.name}/{frame_no}".encode()) % 1000 / 1000 >= EMPTY_FRAME_RATE:
                    continue
                add_sample(img, rows, dst_split, f"bm_{seq_dir.name}_{img.stem}", stats, "brackishmot")


def add_aquarium(stats: dict) -> None:
    base = RAW / "roboflow" / "aquarium_v6"
    for src_split, dst_split in {"train": "train", "valid": "val", "test": "test"}.items():
        img_dir = base / src_split / "images"
        lbl_dir = base / src_split / "labels"
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = lbl_dir / f"{img.stem}.txt"
            rows = filter_label(lbl, AQUARIUM_FISH_ID) if lbl.is_file() else []
            if not rows:
                continue  # no fish left after dropping the other six classes
            add_sample(img, rows, dst_split, f"aq_{src_split}_{img.stem}", stats, "aquarium")


def add_stockfish(stats: dict) -> None:
    """Market-domain single-fish boxes. Mapping keeps the official BrackishMOT
    test split pure: StockFish valid -> val, train+test -> train."""
    base = RAW / "stockfish_yolo"
    for src_split, dst_split in {"train": "train", "valid": "val", "test": "train"}.items():
        img_dir = base / src_split / "images"
        lbl_dir = base / src_split / "labels"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.glob("*.jpg")):
            lbl = lbl_dir / f"{img.stem}.txt"
            rows = filter_label(lbl, FISH_CLASS) if lbl.is_file() else []
            if not rows:
                continue
            add_sample(img, rows, dst_split, f"sf_{src_split}_{img.stem}", stats, "stockfish")


def clean_dir(path: Path, attempts: int = 5) -> None:
    """Remove a tree, tolerating temporary file locks."""
    if not path.exists():
        return
    for _ in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(1.0)
    for item in sorted(path.rglob("*"), reverse=True):
        try:
            item.unlink() if item.is_file() else item.rmdir()
        except OSError:
            pass
    try:
        path.rmdir()
    except OSError:
        pass


def main() -> None:
    # never wipe: resume-safe; stale trees are purged explicitly by hand
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {
        "brackishmot": {"images": 0, "boxes": 0, "background": 0},
        "aquarium": {"images": 0, "boxes": 0, "background": 0},
        "stockfish": {"images": 0, "boxes": 0, "background": 0},
    }

    add_brackishmot(stats)
    add_aquarium(stats)
    add_stockfish(stats)

    (OUT / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {OUT.as_posix()}",
                "train: train/images",
                "val: val/images",
                "test: test/images",
                "nc: 1",
                "names: ['fish']",
            ]
        )
        + "\n"
    )

    summary = {"sources": stats, "splits": {}}
    for split in ("train", "val", "test"):
        lbls = list((OUT / split / "labels").glob("*.txt"))
        boxes = sum(len(p.read_text().splitlines()) for p in lbls)
        summary["splits"][split] = {
            "images": len(list((OUT / split / "images").glob("*.jpg"))),
            "boxes": boxes,
        }
    (OUT / "stats.json").write_text(json.dumps(summary, indent=2))

    for split, s in summary["splits"].items():
        print(f"{split:6s} images={s['images']:6d} boxes={s['boxes']:6d}")
    for src, s in stats.items():
        print(f"{src:12s} images={s['images']:6d} boxes={s['boxes']:6d} background={s['background']:5d}")
    print("dataset:", OUT)


if __name__ == "__main__":
    main()
