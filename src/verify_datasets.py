"""Verify the classification image datasets: counts, integrity, duplicates.

Produces data/data_manifest.csv with one row per verified image and prints
a per-class summary used to plan class balancing.
"""

import csv
import hashlib
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = DATA / "data_manifest.csv"

# source name -> folder containing one subfolder per class
SOURCES = {
    "seafood": DATA / "raw" / "seafood" / "Fish dataset",
    "as_fishfresh": DATA / "raw" / "species_extra" / "AS-FishFresh_Original_dataset",
    "fishnet": DATA / "raw" / "species_extra" / "Dataset",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_source(source: str, base: Path, rows: list, seen_hashes: dict) -> dict:
    stats = {"classes": 0, "images": 0, "corrupt": [], "duplicates": []}
    if not base.is_dir():
        print(f"[{source}] MISSING: {base}")
        return stats

    for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        stats["classes"] += 1
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                stats["corrupt"].append(img_path)
                continue
            h, w = img.shape[:2]
            digest = md5(img_path)
            duplicate_of = seen_hashes.get(digest)
            if duplicate_of is not None:
                stats["duplicates"].append((img_path, duplicate_of))
            else:
                seen_hashes[digest] = img_path
            stats["images"] += 1
            rows.append({
                "source": source,
                "class": class_dir.name,
                "filename": img_path.name,
                "path": str(img_path.relative_to(DATA)),
                "width": w,
                "height": h,
                "md5": digest,
                "duplicate_of": str(duplicate_of) if duplicate_of else "",
            })
    return stats


def main() -> None:
    rows = []
    seen_hashes: dict = {}
    for source, base in SOURCES.items():
        stats = scan_source(source, base, rows, seen_hashes)
        print(f"[{source}] classes={stats['classes']} images={stats['images']} "
              f"corrupt={len(stats['corrupt'])} duplicates={len(stats['duplicates'])}")
        for p in stats["corrupt"][:5]:
            print(f"  corrupt: {p.name}")
        for p, q in stats["duplicates"][:5]:
            print(f"  duplicate: {p.name} == {q.name}")

    per_class = {}
    for r in rows:
        per_class.setdefault((r["source"], r["class"]), 0)
        per_class[(r["source"], r["class"])] += 1
    print("\nPer-class counts:")
    for (source, cls), n in sorted(per_class.items()):
        print(f"  {source:12s} {cls:30s} {n}")

    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nmanifest: {MANIFEST} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
