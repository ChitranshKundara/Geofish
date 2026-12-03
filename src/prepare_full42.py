# -*- coding: utf-8 -*-
"""Append 7 Seafood and 23 Fish4Knowledge classes to the Path-A build.

Seafood Type 4 and Type 7 are merged into one indian_carp class; both are
carp. Neither source records family or session, so the split is
stratified-random, which is a documented limitation. Balance across the 41
classes comes from the loss weights and macro metrics.

Usage
-----
python src/prepare_full42.py
"""

import csv
import hashlib
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEA = ROOT / "data/raw/seafood/Fish dataset"
F4K = Path.home() / ".cache/kagglehub/datasets/nihiremath/fish4knowledge/versions/1/fish4knowedge"
OUT = ROOT / "data/processed/classification_full"
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAP = 250

SEA_MAP = {
    "Type 1 Pomfret": "pomfret",
    "Type 2 Mackerel": "mackerel",
    "Type 3 Black Snapper": "black_snapper",
    "Type 4 Indian Carp": "indian_carp",
    "Type 5 Prawn": "prawn",
    "Type 6 Pink Perch": "pink_perch",
    "Type 7 Indian Carp": "indian_carp",
    "Type 8 Black Pomfret": "black_pomfret",
}


def collect(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG)


def main() -> None:
    rng = random.Random(7)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    # seafood (Type 4+7 merged)
    buckets: dict[str, list] = {}
    for d in sorted(p for p in SEA.iterdir() if p.is_dir()):
        cls = SEA_MAP.get(d.name)
        if cls:
            buckets.setdefault(cls, []).extend(collect(d))
    # f4k: folder 01_name -> name
    for d in sorted(p for p in F4K.iterdir() if p.is_dir()):
        cls = "_".join(d.name.split("_")[1:]).lower()
        buckets.setdefault(cls, []).extend(collect(d))
    for cls in sorted(buckets):
        files = buckets[cls]
        seen, uniq = set(), []
        for p in files:
            h = hashlib.sha1(p.read_bytes()).hexdigest()
            if h not in seen:
                seen.add(h)
                uniq.append(p)
        rng.shuffle(uniq)
        take = uniq[:CAP]
        n_test = max(1, round(len(take) * 0.15))
        n_val = max(1, round(len(take) * 0.15))
        splits = {"test": take[:n_test], "val": take[n_test:n_test + n_val],
                  "train": take[n_test + n_val:]}
        for split, items in splits.items():
            for i, p in enumerate(items):
                dst = OUT / split / cls / f"{cls}_{split}_{i:03d}{p.suffix.lower()}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                manifest.append({"split": split, "class": cls, "file": dst.name})
        print(f"{cls:28s} total={len(take):4d} test={len(splits['test'])} val={len(splits['val'])} train={len(splits['train'])}")
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "file"])
        w.writeheader()
        w.writerows(manifest)
    print("dataset:", OUT)


if __name__ == "__main__":
    main()
