# -*- coding: utf-8 -*-
"""Merge Path-A norm (11 classes) + full norm (30 classes) into all41.

Verifies no filename collisions, merges classes.json. Run after both
normalizations complete.

Usage
-----
python src/merge_all41.py
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "data/processed/classification_patha_norm"
B = ROOT / "data/processed/classification_full_norm"
OUT = ROOT / "data/processed/classification_all41"

for src, name in ((A, "patha"), (B, "full")):
    if not (src / "train").is_dir():
        sys.exit(f"missing input tree (normalization incomplete?): {src}")

if OUT.exists():
    shutil.rmtree(OUT, ignore_errors=True)
names = set()
for src in (A, B):
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
            rel = p.relative_to(src)
            if str(rel) in names:
                sys.exit(f"COLLISION: {rel}")
            names.add(str(rel))
            dst = OUT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
ca = json.loads((A / "classes.json").read_text())
cb = {}
sci = {"pomfret": "Pampus argenteus", "mackerel": "Rastrelliger kanagurta",
       "black_snapper": "Macolor niger", "indian_carp": "Labeo spp.",
       "prawn": "Penaeus spp.", "pink_perch": "Nemipterus spp.", "black_pomfret": "Parastromateus niger"}
for d in sorted((B / "train").iterdir()):
    if d.is_dir():
        cb[d.name] = sci.get(d.name, d.name.replace("_", " "))
overlap = set(ca) & set(cb)
if overlap:
    sys.exit(f"CLASS OVERLAP: {sorted(overlap)}")
ca.update(cb)
(OUT / "classes.json").write_text(json.dumps(ca, indent=2))
print("classes:", len(ca), "images:", len(names))
print("dataset:", OUT)
