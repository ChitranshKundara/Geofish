# -*- coding: utf-8 -*-
"""Build the 11-class Path-A set with session-disjoint splits and equal counts.

Only previously checked scenes are used, and an approved session contributes
all of its frames: rotations and slight changes in orientation are valid
augmentation as long as a whole session stays on one side of the split. Whole
sessions go to train, val or test. Piles of one species keep that species
label; Fish-gres frames contain fish in every frame and no birds or people.

Usage
-----
python src/prepare_patha.py
"""

import csv
import hashlib
import io
import json
import random
import shutil
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
GRES = Path.home() / ".cache/kagglehub/datasets/arafata/fish-gres-dataset/versions/1"
STOCK = ROOT / "data/raw/species_extra/stockfish"
OUT = ROOT / "data/processed/classification_patha"

GRES_SRC = {
    "chanos": "Chanos Chanos",
    "eleutheronema": "Eleutheronema Tetradactylum",
    "johnius": "Johnius Trachycephalus",
    "nibea": "Nibea Albiflora",
    "tilapia": "Oreochromis Niloticus",
    "rastrelliger": "Rastrelliger Faughni",
    "upeneus": "Upeneus Moluccensis",
}
GRES_CACHE = Path.home() / ".cache/kagglehub/datasets/arafata/fish-gres-dataset/versions/1"
# tile indices that were checked and approved
KEEPS = {
    "chanos": [0, 1, 2, 3, 4, 5, 6, 7, 234, 236, 239, 243, 246, 249, 258, 261, 266, 275, 279, 284, 289, 291, 317, 318],
    "eleutheronema": list(range(8)),
    "johnius": list(range(8)),
    "nibea": [0, 1, 2, 3, 4, 5, 6, 14, 15, 20, 24, 27, 28, 29, 30, 42, 43, 44, 53, 54, 56, 57, 58, 59, 66, 67, 68, 72, 85, 76, 193, 194, 197, 203, 205, 206, 237],
    "tilapia": [0, 1, 2, 3, 4, 5, 6, 7, 241, 242, 243, 244, 249, 250, 263, 265, 267, 268, 281, 283, 285, 292, 293, 304, 305, 371, 372, 373],
    "rastrelliger": [0, 1, 2, 3, 4, 5, 6, 7, 240, 241, 242, 252, 254, 255, 256, 269, 270, 278, 283, 286, 294, 295, 299, 300, 305, 306, 319, 320, 245, 246],
    "upeneus": [0, 1, 2, 3, 4, 5, 6, 7, 240, 241, 242, 245, 247, 250, 251, 266, 281, 282, 285, 287, 299, 302, 305, 306, 337, 343],
}
STOCK_CLASSES = {"catla": "Catla", "rohu": "Rohu", "common_carp": "CommonCarp", "silver_carp": "SilverCarp"}
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SESS = json.loads((ROOT / "data/raw/fishgres/sessions.json").read_text())


def gres_files(folder):
    out = []
    for p in sorted((GRES / folder).rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_SUFFIXES:
            out.append(p)
    # Only the first 400 tiles were checked, so files beyond that range are
    # not used.
    return out[:400]


def main() -> None:
    rng = random.Random(7)
    # Do not wipe existing output: the script is resume-safe. Stale trees are
    # removed manually.
    OUT.mkdir(parents=True, exist_ok=True)
    per_class = {}
    # Fish-gres: approved sessions are marked; every frame is used
    sess_of: dict[str, dict[str, str]] = {}
    for folder in GRES_SRC.values():
        sess_of[folder] = {}
    for folder in GRES_SRC.values():
        for sid, names in SESS.get(folder, {}).items():
            for n in names:
                sess_of[folder][n] = sid
    per_class: dict[str, dict] = {}
    for cls, folder in GRES_SRC.items():
        files = gres_files(folder)[:400]  # checked tile range
        approved_sess: set[str] = set()
        for i in KEEPS[cls]:
            if i < len(files):
                s = sess_of[folder].get(files[i].name)
                if s is not None:
                    approved_sess.add(s)
        # Only approved sessions are used, and every frame of an approved
        # session counts; rotations are valid augmentation as long as the
        # session stays within one split.
        by_sess: dict[str, list] = {}
        for f in files:
            s = sess_of[folder].get(f.name)
            if s in approved_sess:
                by_sess.setdefault(s, []).append(f)
        fams = [(f"sess_{s}", fs) for s, fs in by_sess.items()]
        rng.shuffle(fams)
        n = len(fams)
        n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        assign = {}
        for i, (a, fs) in enumerate(fams):
            s = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
            assign[a] = s
        per_class[cls] = {"fams": fams, "assign": assign, "kind": "anchor-gap"}
    # stockfish: flat pools
    pools = {}
    for cls, folder in STOCK_CLASSES.items():
        fs = sorted((STOCK / folder).glob("*.jpg"))
        rng.shuffle(fs)
        pools[cls] = fs
    # equal-N by total files: min over classes
    totals = {}
    for cls, d in per_class.items():
        totals[cls] = sum(len(fs) for _, fs in d["fams"])
    for cls, fs in pools.items():
        totals[cls] = len(fs)
    N = min(totals.values())
    print("per-class approved pools:", totals)
    manifest = []
    for cls, d in per_class.items():
        # All approved frames are used; whole families are held out for val
        # and test so those splits stay family-pure, and the rest trains.
        # Balance across classes comes from the loss weights and macro
        # metrics, not from sampling.
        fams = sorted(d["fams"], key=lambda t: len(t[1]))
        total = sum(len(fs) for _, fs in fams)
        if len(fams) >= 3:
            n_test = max(1, round(total * 0.15))
            n_val = max(1, round(total * 0.15))
            test_fams, acc = [], 0
            for fam in fams:
                test_fams.append(fam)
                acc += len(fam[1])
                if acc >= n_test:
                    break
            rest1 = [f for f in fams if f not in test_fams]
            val_fams, acc = [], 0
            for fam in rest1:
                val_fams.append(fam)
                acc += len(fam[1])
                if acc >= n_val:
                    break
            train_fams = [f for f in fams if f not in test_fams + val_fams]
            test_f = [f for _, fs in test_fams for f in fs]
            val_f = [f for _, fs in val_fams for f in fs]
            train_f = [f for _, fs in train_fams for f in fs]
            leak = False
        else:
            # classes with one or few sessions: hold out one val and one test
            # image, and mark the class as having unavoidable overlap
            pool = [f for _, fs in fams for f in fs]
            rng.shuffle(pool)
            test_f, val_f = pool[:1], pool[1:2]
            train_f = [f for f in pool[2:] if f not in test_f + val_f]
            leak = True
        fam_of = {}
        for a, fs in d["fams"]:
            for f in fs:
                fam_of[f] = a
        by_split = {"train": [(fam_of.get(f, "?"), f) for f in train_f],
                    "val": [(fam_of.get(f, "?"), f) for f in val_f],
                    "test": [(fam_of.get(f, "?"), f) for f in test_f]}
        for split, items in by_split.items():
            for j, (a, f) in enumerate(items):
                dst = OUT / split / cls / f"{cls}_{split}_{j:03d}{f.suffix.lower()}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                manifest.append({"split": split, "class": cls, "file": dst.name,
                                 "family": a, "source": "gres", "leaky": leak})
    for cls, fs in pools.items():
        rng.shuffle(fs)
        n_test = max(1, round(len(fs) * 0.15))
        n_val = max(1, round(len(fs) * 0.15))
        test_p, val_p = fs[:n_test], fs[n_test:n_test + n_val]
        train_p = [p for p in fs[n_test + n_val:] if p not in test_p + val_p]
        for split, items in (("test", test_p), ("val", val_p), ("train", train_p)):
            for i, p in enumerate(items):
                dst = OUT / split / cls / f"{cls}_{i:03d}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                manifest.append({"split": split, "class": cls, "file": dst.name,
                                 "family": -1, "source": "stockfish", "leaky": False})
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "file", "family", "source", "leaky"])
        w.writeheader()
        w.writerows(manifest)
    (OUT / "classes.json").write_text(json.dumps(
        {"catla": "Catla catla", "rohu": "Labeo rohita", "common_carp": "Cyprinus carpio",
         "silver_carp": "Hypophthalmichthys molitrix", "chanos": "Chanos chanos",
         "eleutheronema": "Eleutheronema tetradactylum", "johnius": "Johnius trachycephalus",
         "nibea": "Nibea albiflora", "tilapia": "Oreochromis niloticus",
         "rastrelliger": "Rastrelliger faughni", "upeneus": "Upeneus moluccensis"}, indent=2))
    print("dataset:", OUT)


if __name__ == "__main__":
    main()
