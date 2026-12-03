"""Extract counting ground truth from the BrackishMOT annotations.

MOTChallenge ground truth gives every fish a persistent track id, so the
number of distinct ids inside a sequence is the true number of fish that
visited the frame. That is the reference used to score the detector plus
tracker counting pipeline, and it needs no manual counting.

Writes
------
data/processed/counting/sequence_counts.csv  one row per test sequence
data/processed/counting/frame_counts.csv     one row per annotated frame
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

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
OUT = ROOT / "data" / "processed" / "counting"
FISH_CLASS_IDS = {2, 5}  # fish, small_fish


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sequence_rows = []
    frame_rows = []

    for split in ("train", "test"):
        for seq_dir in sorted((SRC / split).iterdir()):
            gt_path = seq_dir / "gt" / "gt.txt"
            if not gt_path.is_file():
                continue

            frame_rate = 15
            for line in (seq_dir / "seqinfo.ini").read_text().splitlines():
                if line.startswith("frameRate"):
                    frame_rate = int(line.split("=")[1])

            ids_per_frame: dict[int, set[int]] = defaultdict(set)
            with open(gt_path, newline="") as f:
                for row in csv.reader(f):
                    if len(row) < 9 or int(row[7]) not in FISH_CLASS_IDS:
                        continue
                    ids_per_frame[int(row[0])].add(int(row[1]))

            all_ids = set().union(*ids_per_frame.values()) if ids_per_frame else set()
            per_frame = [len(v) for v in ids_per_frame.values()]
            sequence_rows.append(
                {
                    "split": split,
                    "sequence": seq_dir.name,
                    "frame_rate": frame_rate,
                    "annotated_frames": len(ids_per_frame),
                    "unique_fish": len(all_ids),
                    "mean_fish_per_frame": round(sum(per_frame) / len(per_frame), 2) if per_frame else 0,
                    "max_fish_per_frame": max(per_frame) if per_frame else 0,
                }
            )
            for frame, ids in sorted(ids_per_frame.items()):
                frame_rows.append({"sequence": seq_dir.name, "frame": frame, "fish": len(ids)})

    with open(OUT / "sequence_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sequence_rows[0]))
        writer.writeheader()
        writer.writerows(sequence_rows)
    with open(OUT / "frame_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sequence", "frame", "fish"])
        writer.writeheader()
        writer.writerows(frame_rows)

    test = [r for r in sequence_rows if r["split"] == "test"]
    print(f"sequences={len(sequence_rows)} (test={len(test)}) frames={len(frame_rows)}")
    print(f"test fish per sequence: min={min(r['unique_fish'] for r in test)} "
          f"max={max(r['unique_fish'] for r in test)} "
          f"mean={sum(r['unique_fish'] for r in test) / len(test):.1f}")


if __name__ == "__main__":
    main()
