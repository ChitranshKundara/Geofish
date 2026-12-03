"""Two-stage test interface: detect fish boxes, classify each crop.

Thin CLI over src/inference.py (shared with the dashboard).

Usage
-----
python src/predict.py --image data/processed/detection/test/images/bm_brackishMOT-33_000081.jpg
python src/predict.py --image photo.jpg --no-detect --cls-tag dinov2_s14_reg_lr1e5_all41
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--no-detect", action="store_true")
    p.add_argument("--det-weights", default=None)
    p.add_argument("--cls-tag", default=None)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--cls-thresh", type=float, default=0.6)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--underwater", action="store_true")
    p.add_argument("--area", type=float, default=500.0)
    p.add_argument("--depth", type=float, default=1.5)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from inference import run_image

    args = parse_args()
    entry = run_image(Path(args.image), args.device, cls_tag=args.cls_tag,
                      det_weights=args.det_weights, conf=args.conf,
                      cls_thresh=args.cls_thresh, clean=args.clean,
                      underwater=args.underwater, area_m2=args.area, depth_m=args.depth,
                      no_detect=args.no_detect)
    for d in entry["detections"]:
        print(f"box {d['box']} -> {d['species']} {d['confidence']}")
    print(f"count={entry['count']} known={entry['count_known']} "
          f"areal={entry['areal_N_per_m2']} vol={entry['volumetric_N_per_m3']}")
    if entry.get("note"):
        print(entry["note"])
    print("saved:", entry["annotated_path"], "|", entry["scan_id"])


if __name__ == "__main__":
    main()
