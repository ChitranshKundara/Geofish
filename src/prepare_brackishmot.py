"""Convert BrackishMOT (MOTChallenge format) into YOLO detection format.

Each sequence folder holds img1/*.jpg frames and gt/gt.txt with rows
frame,id,x,y,w,h,conf,class,visibility. The Brackish dataset annotates six
coarse categories: 1=crab, 2=fish, 3=jellyfish, 4=shrimp, 5=small_fish,
6=starfish. Only the two fish categories are kept and both are remapped to a
single class "fish" (id 0), since species identification happens in the
classifier stage. The converted tree is written under data/raw/detection/
with the official train/test split preserved.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path.home() / ".cache" / "kagglehub" / "datasets" / "maltepedersen" / "brackishmot" / "versions" / "4" / "BrackishMOT"
OUT = ROOT / "data" / "raw" / "detection" / "brackishmot_yolo"

# MOT gt rows: frame, id, x, y, w, h, conf, class, visibility
FISH_CLASS_IDS = {2, 5}  # 2 = fish, 5 = small_fish


def convert_sequence(seq_dir: Path, split: str, stats: dict) -> None:
    gt_path = seq_dir / "gt" / "gt.txt"
    img_dir = seq_dir / "img1"
    if not gt_path.is_file() or not img_dir.is_dir():
        return

    out_img = OUT / split / "images" / seq_dir.name
    out_lbl = OUT / split / "labels" / seq_dir.name
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    width = height = None
    for line in (seq_dir / "seqinfo.ini").read_text().splitlines():
        if line.startswith("imWidth"):
            width = int(line.split("=")[1])
        elif line.startswith("imHeight"):
            height = int(line.split("=")[1])

    boxes_by_frame: dict[int, list[str]] = {}
    with open(gt_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 9:
                continue
            obj_class = int(row[7])
            if obj_class not in FISH_CLASS_IDS:
                continue
            frame = int(row[0])
            x, y, w, h = (float(v) for v in row[2:6])
            if w <= 0 or h <= 0:
                continue
            cx = min(max((x + w / 2) / width, 0.0), 1.0)
            cy = min(max((y + h / 2) / height, 0.0), 1.0)
            nw = min(w / width, 1.0)
            nh = min(h / height, 1.0)
            boxes_by_frame.setdefault(frame, []).append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            stats["boxes"] += 1

    for img_path in sorted(img_dir.glob("*.jpg")):
        frame_no = int(img_path.stem)
        dst_img = out_img / img_path.name
        if not dst_img.exists():
            dst_img.write_bytes(img_path.read_bytes())
        labels = boxes_by_frame.get(frame_no, [])
        (out_lbl / (img_path.stem + ".txt")).write_text("\n".join(labels))
        stats["frames"] += 1
        stats["empty_frames"] += 0 if labels else 1


def main() -> None:
    stats = {"frames": 0, "boxes": 0, "empty_frames": 0}
    for split in ("train", "test"):
        for seq_dir in sorted((SRC / split).iterdir()):
            if seq_dir.is_dir():
                convert_sequence(seq_dir, split, stats)
                print(f"converted {split}/{seq_dir.name}")
    print(f"total frames={stats['frames']} boxes={stats['boxes']} empty_frames={stats['empty_frames']}")


if __name__ == "__main__":
    main()
