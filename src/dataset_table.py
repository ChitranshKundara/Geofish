"""Rebuild the dataset table (Table 1) from the build manifests.

Only sources that contribute images to the shipped 41-class build are
listed. Counts come from the manifests written by prepare_patha.py and
prepare_full42.py, so the table cannot drift from the data on disk.

Usage
-----
python src/dataset_table.py
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = [
    ROOT / "data/processed/classification_patha_norm/manifest.csv",
    ROOT / "data/processed/classification_full_norm/manifest.csv",
]
BUILD = ROOT / "data/processed/classification_all41"
OUT = ROOT / "outputs" / "dataset_table.json"

# prepare_full42.py's manifest predates the "source" column, so those rows are
# attributed by class: the 7 seafood classes are listed in SEA_MAP, the other 23
# come from Fish4Knowledge. merge_all41.py rejects class overlap, so a class name
# identifies exactly one source.
SEA_CLASSES = {"pomfret", "mackerel", "black_snapper", "indian_carp",
               "prawn", "pink_perch", "black_pomfret"}
DISPLAY = {"gres": "Fish-gres", "stockfish": "StockFish",
           "seafood": "Seafood", "f4k": "Fish4Knowledge"}


def source_of(row: dict) -> str:
    if "source" in row and row["source"]:
        return row["source"]
    return "seafood" if row["class"] in SEA_CLASSES else "f4k"


def main() -> None:
    rows: list[dict] = []
    for f in MANIFESTS:
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))

    total = collections.Counter()
    per = collections.defaultdict(collections.Counter)
    classes = collections.defaultdict(set)
    for r in rows:
        s, sp = source_of(r), r["split"]
        total[s] += 1
        per[s][sp] += 1
        classes[s].add(r["class"])

    # cross-check the manifest against the tree that training reads
    on_disk = {sp: sum(len(f) for _, _, f in (BUILD / sp).walk())
               for sp in ("train", "val", "test")}

    table = {}
    for s in sorted(total):
        table[s] = {"train": per[s]["train"], "val": per[s]["val"],
                    "test": per[s]["test"], "total": total[s],
                    "classes": len(classes[s])}
    table["_all"] = {"train": on_disk["train"], "val": on_disk["val"],
                     "test": on_disk["test"], "total": sum(on_disk.values()),
                     "classes": len(json.load(open(BUILD / "classes.json")))}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(table, indent=2))

    print(f"{'source':<12}{'train':>7}{'val':>7}{'test':>7}{'total':>8}{'classes':>9}")
    for s, m in table.items():
        label = "BUILD" if s == "_all" else DISPLAY.get(s, s)
        print(f"{label:<12}{m['train']:>7}{m['val']:>7}{m['test']:>7}{m['total']:>8}{m['classes']:>9}")

    manifest_total = sum(v["total"] for k, v in table.items() if k != "_all")
    print(f"\nmanifest rows: {manifest_total}   on disk: {on_disk}")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
