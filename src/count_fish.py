"""Count fish in the BrackishMOT test sequences and score the count.

Each sequence is fed to YOLOv8 + a tracker. The number of distinct track ids
the tracker assigns is the predicted number of fish in that clip, which is
compared with the ground truth extracted from the MOT annotations.

Both trackers shipped with Ultralytics are evaluated so their counts can be
compared: ByteTrack and BoT-SORT.

Usage
-----
python src/count_fish.py --weights runs/detect/fish_yolov8s/weights/best.pt --device 0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SRC = (
    Path.home()
    / ".cache"
    / "kagglehub"
    / "datasets"
    / "maltepedersen"
    / "brackishmot"
    / "versions"
    / "4"
    / "BrackishMOT"
)
GT_CSV = ROOT / "data" / "processed" / "counting" / "sequence_counts.csv"
OUT = ROOT / "outputs" / "counting"

TRACKERS = {"bytetrack": "bytetrack.yaml", "botsort": "botsort.yaml"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"))
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=512,
                   help="512 matches the detector's training resolution and test scoring")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    p.add_argument("--trackers", nargs="+", default=list(TRACKERS))
    return p.parse_args()


def load_ground_truth() -> dict[str, int]:
    with open(GT_CSV, newline="") as f:
        return {
            row["sequence"]: int(row["unique_fish"])
            for row in csv.DictReader(f)
            if row["split"] == "test"
        }


def count_sequence(model: YOLO, seq_dir: Path, tracker: str, args) -> int:
    frames = sorted((seq_dir / "img1").glob("*.jpg"))[:: args.stride]
    ids: set[int] = set()
    for start in range(0, len(frames), 40):
        for result in model.track(
            source=[str(f) for f in frames[start:start + 40]],
            tracker=TRACKERS[tracker],
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            persist=True,
            verbose=False,
            stream=True,
        ):
            if result.boxes is None or result.boxes.id is None:
                continue
            ids.update(int(i) for i in result.boxes.id.tolist())
    model.predictor.trackers[0].reset()  # ids must restart for the next sequence
    return len(ids)


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    truth = load_ground_truth()
    model = YOLO(args.weights)

    rows = []
    for tracker in args.trackers:
        for name, expected in sorted(truth.items()):
            seq_dir = SRC / "test" / name
            if not seq_dir.is_dir():
                continue
            predicted = count_sequence(model, seq_dir, tracker, args)
            rows.append(
                {
                    "tracker": tracker,
                    "sequence": name,
                    "predicted": predicted,
                    "expected": expected,
                    "abs_error": abs(predicted - expected),
                }
            )
            print(f"{tracker:9s} {name}: predicted={predicted:3d} expected={expected:3d}")

    summary = {}
    for tracker in args.trackers:
        rows_t = [r for r in rows if r["tracker"] == tracker]
        subset = [r for r in rows_t if r["expected"] > 0]
        errors = [r["abs_error"] for r in subset]
        mae = sum(errors) / len(errors)
        rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
        mape = 100 * sum(r["abs_error"] / r["expected"] for r in subset) / len(subset)
        # zero-GT clips are excluded from the relative metrics (MAPE is undefined
        # there) but kept in the *_all block, so a false-positive count on an
        # empty tank cannot disappear from the reported error
        all_errors = [r["abs_error"] for r in rows_t]
        summary[tracker] = {
            "sequences": len(subset),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "mape_percent": round(mape, 3),
            "sequences_all": len(rows_t),
            "mae_all": round(sum(all_errors) / len(all_errors), 3),
            "rmse_all": round(math.sqrt(sum(e * e for e in all_errors) / len(all_errors)), 3),
        }
        print(f"{tracker}: MAE={mae:.2f} RMSE={rmse:.2f} MAPE={mape:.2f}% "
              f"(all {len(rows_t)} seqs incl. zero-GT: MAE={summary[tracker]['mae_all']:.2f} "
              f"RMSE={summary[tracker]['rmse_all']:.2f})")

    with open(OUT / "per_sequence.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("written:", OUT)


if __name__ == "__main__":
    main()
