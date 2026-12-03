"""Shared inference engine for predict.py and the dashboard.

Every run appends one record to outputs/scans.jsonl (the Taxonomy Archive).
All predictions carry confidences; below-threshold crops are reported as
unknown rather than forcing a wrong name.
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PRED = OUT / "predictions"
REGISTRY = OUT / "scans.jsonl"

ALL41 = ROOT / "data" / "processed" / "classification_all41"

# tag -> dataset root the weights were trained on. All shipped weights use the
# 41-class build; the checkpoint itself stores the class order.
TAG_DATA = {
    "resnet_all41": ALL41,
    "resnet18_all41_s42": ALL41,
    "resnet18_all41_s43": ALL41,
    "resnet18_all41_s44": ALL41,
    "effnet_all41_s42": ALL41,
    "vit_all41_s42": ALL41,
    "scratch_all41_s42": ALL41,
    # the transformer rungs were fine-tuned at 1e-5; at 1e-4 the loss stays at
    # ln(41), which is uniform output
    "dinov2_s14_lr1e5_all41": ALL41,
    "dinov2_s14_reg_lr1e5_all41": ALL41,
    "dinov2_b14_colab": ALL41,
}

# used when no tag is given: the documented default first, then the strongest
# alternatives
PREFERENCE = ["resnet_all41", "dinov2_s14_reg_lr1e5_all41", "resnet18_all41_s43",
              "vit_all41_s42", "effnet_all41_s42", "dinov2_b14_colab"]

CLF_TF = transforms.Compose([transforms.ToPILImage(), transforms.Resize(256),
                             transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

_net_cache: dict = {}
_det_cache: dict = {}


def get_detector(path: Path):
    if str(path) not in _det_cache:
        from ultralytics import YOLO
        _det_cache[str(path)] = YOLO(str(path))
    return _det_cache[str(path)]


def pick_classifier(explicit: str | None = None) -> tuple[str, Path] | tuple[None, None]:
    if explicit:
        w = ROOT / "models" / "classification" / f"{explicit}_best.pt"
        return (explicit, w) if w.exists() else (None, None)
    for tag in PREFERENCE:
        w = ROOT / "models" / "classification" / f"{tag}_best.pt"
        if w.exists():
            return tag, w
    return None, None


def load_classifier(tag: str, device: torch.device):
    if tag in _net_cache:
        return _net_cache[tag]
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import torch.nn as nn
    from train_classifier import build_model
    ckpt = torch.load(ROOT / "models" / "classification" / f"{tag}_best.pt",
                      map_location=device, weights_only=False)
    if "embed" in ckpt and "head" in ckpt:
        net, _, _ = build_model(ckpt.get("model", "resnet50"), len(ckpt["classes"]))
        import torch.nn as nn2
        net.fc = nn.Sequential(nn.Linear(net.fc.in_features, 256), nn.ReLU(), nn.Linear(256, 128))
        net.load_state_dict(ckpt["embed"])
        head = nn.Linear(128, len(ckpt["classes"]))
        head.load_state_dict(ckpt["head"])
        net.to(device).eval()
        head.to(device).eval()
        combo = (net, head)
    else:
        net, _, _ = build_model(ckpt.get("model", "resnet50"), len(ckpt["classes"]))
        net.load_state_dict(ckpt["state"])
        net.to(device).eval()
        combo = (net, None)
    temp, ood = 1.0, None
    meta = ROOT / "models" / "classification" / f"{tag}_meta.json"
    if meta.exists():
        try:
            m = __import__("json").loads(meta.read_text())
            temp = float(m.get("temperature", 1.0))
            ood = m.get("ood_energy_thresh")
            ood = float(ood) if ood is not None else None
        except (ValueError, TypeError, KeyError):
            pass
    _net_cache[tag] = (combo, ckpt["classes"], temp, ood)
    return _net_cache[tag]


def find_detector(explicit: str | None = None) -> Path | None:
    cands = [Path(explicit)] if explicit else []
    cands += [ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt",
              ROOT / "runs" / "smoke" / "det" / "weights" / "best.pt"]
    for c in cands:
        if c.exists():
            return c
    return None


def record(entry: dict) -> dict:
    entry = {"scan_id": f"SCAN-{uuid.uuid4().hex[:6].upper()}", "time": time.strftime("%H:%M"),
             **entry}
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def read_registry() -> list[dict]:
    if not REGISTRY.exists():
        return []
    rows = []
    for line in REGISTRY.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[::-1]


def load_habitat() -> dict:
    path = ROOT / "data" / "species_habitat_table.csv"
    table = {}
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                table[row["common_name"]] = row
    return table


_rembg_session = None


def gray_bg(crop_bgr):
    """Composite the crop onto the gray background used in training (rembg u2net)."""
    global _rembg_session
    if _rembg_session is None:
        from rembg import new_session
        _rembg_session = new_session("u2net")
    from rembg import remove
    import PIL.Image
    cut = remove(PIL.Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)),
                 session=_rembg_session)
    a = np.array(cut)[..., 3].astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (3, 3), 0)[..., None]
    comp = (np.array(cut)[..., :3] * a + 128 * (1 - a)).astype(np.uint8)
    return cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)


CARP_FAMILY = {"rohu", "catla", "mrigal", "common_carp", "grass_carp", "silver_carp"}


def classify_crop(crop_bgr, net, classes: list[str], device, thresh: float, tta: bool = True,
                  temperature: float = 1.0, ood_thresh: float | None = None, head=None) -> dict:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import torch.nn.functional as F

    def forward(t):
        z = F.normalize(net(t), dim=1) if head is not None else net(t)
        return head(z) if head is not None else z

    with torch.no_grad():
        t = CLF_TF(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        logits = forward(t)
        if tta:
            logits = logits + forward(torch.flip(t, [3]))
            logits = logits / 2
        energy = float(-torch.logsumexp(logits / temperature, dim=1))
        if ood_thresh is not None and energy > ood_thresh:
            return {"species": "unknown", "confidence": 0.0,
                    "note": "not a fish photo?", "ood_energy": round(energy, 2), "top3": []}
        probs = (logits / temperature).softmax(1)[0]
    i = int(probs.argmax())
    conf = float(probs[i])
    ranked = sorted(((float(p), c) for p, c in zip(probs.tolist(), classes)), reverse=True)[:3]
    top3 = [(c, round(float(p), 3)) for p, c in ranked]
    group = ("carp family — siblings easily confused, treat species as provisional"
             if {c for c, _ in top3} <= CARP_FAMILY else None)
    if conf < thresh:
        best_c, best_p = top3[0]
        return {"species": "unknown", "confidence": round(conf, 3),
                "note": f"best guess {best_c} {best_p} — below gate; not one of the trained species?",
                "top3": top3, "group": group}
    return {"species": classes[i], "confidence": round(conf, 3), "top3": top3, "group": group}


def run_image(image: Path, device, cls_tag: str | None = None, det_weights: str | None = None,
              conf: float = 0.25, cls_thresh: float = 0.6, clean: bool = False,
              underwater: bool = False, area_m2: float = 500.0, depth_m: float = 1.5,
              no_detect: bool = False, on_box=None, min_area_frac: float = 0.02,
              gray: bool | None = None) -> dict:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from train_classifier import resolve_device
    device = resolve_device(device) if isinstance(device, str) else device
    img = cv2.imread(str(image))
    if img is None:
        raise SystemExit(f"cannot read: {image}")
    cleaning = {}
    if clean:
        from preprocess import clean as preclean
        img, cleaning = preclean(img, underwater=underwater)

    det = None if no_detect else find_detector(det_weights)
    boxes: list[tuple[int, int, int, int]] = []
    if det is None:
        h, w = img.shape[:2]
        boxes = [(0, 0, w, h)]
    else:
        res = get_detector(det).predict(str(image), conf=conf, verbose=False)[0]
        boxes = [tuple(map(int, b)) for b in res.boxes.xyxy.cpu().tolist()]

    tag, _ = pick_classifier(cls_tag)
    if gray is None:
        dname = TAG_DATA.get(tag, ROOT).name
        gray = tag is not None and ("norm" in dname or "all41" in dname)
    detections = []
    annotated = img.copy()
    fallback_note = None
    if not no_detect and det is not None and not boxes:
        h, w = img.shape[:2]
        boxes = [(0, 0, w, h)]
        fallback_note = "detector found nothing — whole-image fallback"
    if tag is None:
        note = "no classifier weights — train: python src/train_classifier.py --model resnet50 --device 0"
    else:
        net, classes, temp, ood = load_classifier(tag, device)
        combo_net, combo_head = net if isinstance(net, tuple) else (net, None)
        note = None
        h_img, w_img = img.shape[:2]
        img_area = max(h_img * w_img, 1)
        kept = []
        for (x1, y1, x2, y2) in boxes:
            if (x2 - x1) * (y2 - y1) / img_area >= min_area_frac:
                kept.append((x1, y1, x2, y2))
        dropped = len(boxes) - len(kept)
        n_boxes = len(kept)
        for bi, (x1, y1, x2, y2) in enumerate(kept):
            if on_box is not None:
                on_box(bi + 1, n_boxes)
            crop = img[max(y1, 0):y2, max(x1, 0):x2]
            if crop.size == 0:
                continue
            if clean:
                from preprocess import clean as pc
                crop, _ = pc(crop, underwater=underwater)
            if gray:
                try:
                    crop = gray_bg(crop)
                except Exception:
                    pass
            r = classify_crop(crop, combo_net, classes, device, cls_thresh,
                              temperature=temp, ood_thresh=ood, head=combo_head)
            r["box"] = [x1, y1, x2, y2]
            r["area_frac"] = round((x2 - x1) * (y2 - y1) / img_area, 4)
            detections.append(r)
            col = (0, 255, 0) if r["species"] != "unknown" else (0, 165, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
            cv2.putText(annotated, f"{r['species']} {r['confidence']:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        if dropped:
            cleaning["dropped_slivers"] = dropped

    PRED.mkdir(parents=True, exist_ok=True)
    art = PRED / f"pred_{image.stem}.jpg"
    cv2.imwrite(str(art), annotated)
    n = sum(1 for d in detections if d["species"] != "unknown")
    known = [d for d in detections if d["species"] != "unknown"]
    pool = known or detections
    primary = max(pool, key=lambda d: d.get("area_frac", 0)) if pool else None
    if fallback_note:
        cleaning["fallback"] = fallback_note
    entry = record({"modality": "image", "file": image.name, "art": art.name,
                    "model": tag, "detector": det.name if det else None,
                    "count": len(detections), "count_known": n,
                    "areal_N_per_m2": round(n / area_m2, 4),
                    "volumetric_N_per_m3": round(n / (area_m2 * depth_m), 4),
                    "detections": detections, "cleaning": cleaning, "note": note,
                    "primary": ({k: primary[k] for k in ("species", "confidence", "box")}
                                if primary else None)})
    entry["annotated_path"] = str(art)
    return entry


def sample_video_frames(video: Path, stride: int = 15, max_frames: int = 40) -> list:
    cap = cv2.VideoCapture(str(video))
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(frame)
        i += 1
    cap.release()
    return frames
