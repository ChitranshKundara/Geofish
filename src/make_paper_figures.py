"""Generate the figures used in the paper.

The classification figures are produced by running the shipped ResNet50 over
the held-out test split, so the confusion matrix and the prediction montage
come from the same weights that the paper documents. The detector and
robustness figures are read from the saved metric files.

Outputs land in docs/figures/.

Usage
-----
python src/make_paper_figures.py --device 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_classifier import build_model, resolve_device

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "classification_all41"
MODELS = ROOT / "models" / "classification"
METRICS = ROOT / "outputs" / "classifier_metrics"
OUT = ROOT / "docs" / "figures"

# short display names for the species shown in the montage
COMMON = {
    "catla": "catla",
    "rohu": "rohu",
    "common_carp": "common carp",
    "silver_carp": "silver carp",
    "tilapia": "tilapia",
    "amphiprion_clarkii": "Clark's anemonefish",
    "dascyllus_reticulatus": "reticulate damselfish",
    "pomfret": "silver pomfret",
    "mackerel": "Indian mackerel",
    "prawn": "prawn",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--only", default="",
                   help="comma-separated figures to rebuild, for example detection")
    return p.parse_args()


def _box(ax, x, y, w, h, title, lines=(), fill="#eef3f8", edge="#41618a",
         title_size=8.6, line_size=7.1):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                           linewidth=1.1, edgecolor=edge, facecolor=fill)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top",
            fontsize=title_size, weight="bold", color="#1f2f45")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.8 - i * 2.15, line, ha="center", va="top",
                fontsize=line_size, color="#40536b")


def _arrow(ax, x1, y1, x2, y2, dashed=False, color="#41618a"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.0,
                                 linestyle="--" if dashed else "-", color=color))


def system_architecture() -> None:
    """Overall data, training, inference and output architecture."""
    fig, ax = plt.subplots(figsize=(9.0, 5.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    lanes = [(0.5, 24.0, "DATA"), (25.5, 49.0, "PREPARE AND TRAIN"),
             (50.5, 74.0, "MODELS"), (75.5, 99.5, "OUTPUTS")]
    for x0, x1, label in lanes:
        ax.text((x0 + x1) / 2, 54.4, label, ha="center", va="center",
                fontsize=9.2, weight="bold", color="#1f2f45")
        ax.plot([x1, x1], [1.0, 53.0], color="#c3ccd8", linewidth=0.8, linestyle=":")

    _box(ax, 1.0, 38.5, 22.0, 13.0, "Classification corpora",
         ("Fish4Knowledge: 23 classes", "Indian Seafood: 7 classes",
          "Fish-gres: 7 classes", "StockFish: 4 classes"),
         fill="#eef3f8", edge="#41618a")
    _box(ax, 1.0, 22.5, 22.0, 13.0, "Detection corpora",
         ("BrackishMOT video", "Aquarium photographs", "One class: fish"),
         fill="#e8f0e6", edge="#4f7a48")
    _box(ax, 1.0, 6.0, 22.0, 13.0, "Field input",
         ("Camera image or video frame", "Fixed or boat-mounted", "River or pond site"),
         fill="#f3ecdf", edge="#8a6a3c")

    _box(ax, 26.0, 38.5, 22.0, 13.0, "41-class build",
         ("6,838 images", "4,558 / 1,127 / 1,153",
          "Content-hash dedup", "Gray background, 224 px"),
         fill="#eef3f8", edge="#41618a")
    _box(ax, 26.0, 22.5, 22.0, 13.0, "Detection build",
         ("1,000 test images", "4,392 boxes",
          "Boxes clipped, empties kept", "Resize 512 px"),
         fill="#e8f0e6", edge="#4f7a48")
    _box(ax, 26.0, 6.0, 22.0, 13.0, "Frame preparation",
         ("Resize to 512 px", "ImageNet normalization",
          "One forward pass per frame"),
         fill="#f3ecdf", edge="#8a6a3c")

    _box(ax, 51.0, 38.5, 22.0, 13.0, "Classifier ladder",
         ("Scratch, ResNet18, ResNet50", "EfficientNet-B0, ViT-B/16",
          "DINOv2-S/14, S/14-reg, B/14", "Linear head: 41 classes"),
         fill="#eef3f8", edge="#41618a")
    _box(ax, 51.0, 22.5, 22.0, 13.0, "Detector ladder",
         ("YOLOv8n, YOLOv8s, YOLOv8m", "COCO-pretrained weights",
          "Three output scales", "Confidence threshold 0.25"),
         fill="#e8f0e6", edge="#4f7a48")
    _box(ax, 51.0, 6.0, 22.0, 13.0, "Deployed inference stack",
         ("YOLOv8s detector", "Crop each box to 224 px",
          "ResNet50 classifier", "Softmax gate at 0.6"),
         fill="#f3ecdf", edge="#8a6a3c")

    _box(ax, 76.0, 38.5, 22.0, 13.0, "Species output",
         ("Label + confidence", "Unknown below 0.6", "41 supported labels"),
         fill="#f7e9e9", edge="#8a4141")
    _box(ax, 76.0, 22.5, 22.0, 13.0, "Count and density",
         ("BoT-SORT identities", "8 by 8 center grid",
          "Gaussian KDE", "Areal and volumetric"),
         fill="#f7e9e9", edge="#8a4141")
    _box(ax, 76.0, 6.0, 22.0, 13.0, "Site report",
         ("Species, count, density", "Folium map, six sites",
          "Water-quality RF, MLP"),
         fill="#f7e9e9", edge="#8a4141")

    _arrow(ax, 23.2, 45.0, 25.8, 45.0)
    _arrow(ax, 23.2, 29.0, 25.8, 29.0)
    _arrow(ax, 23.2, 12.5, 25.8, 12.5)
    _arrow(ax, 48.2, 45.0, 50.8, 45.0)
    _arrow(ax, 48.2, 29.0, 50.8, 29.0)
    _arrow(ax, 73.2, 45.0, 75.8, 45.0)
    _arrow(ax, 73.2, 29.0, 75.8, 29.0)
    _arrow(ax, 62.0, 22.2, 62.0, 19.2, dashed=True)
    _arrow(ax, 62.0, 38.2, 62.0, 35.8, dashed=True)
    _arrow(ax, 73.2, 12.5, 75.8, 12.5)
    _arrow(ax, 87.0, 22.2, 87.0, 19.2)
    _arrow(ax, 87.0, 38.2, 87.0, 35.8)

    ax.text(50.0, 2.6, "Dashed arrows transfer trained weights; solid arrows transfer data.",
            ha="center", va="center", fontsize=7.4, style="italic", color="#5a6b80")
    ax.text(50.0, 56.6, "GeoFish-AI system architecture", ha="center", va="center",
            fontsize=12.0, weight="bold", color="#1f2f45")
    fig.tight_layout()
    fig.savefig(OUT / "fig_system_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def model_blocks() -> None:
    """Layer stacks for the four architecture families, one row per family."""
    rows = [
        ("ResNet50", [
            ("Stem", 12, "7x7/2\n112 px"),
            ("layer1", 15, "3 blocks\n56x56, 256"),
            ("layer2", 15, "4 blocks\n28x28, 512"),
            ("layer3", 15, "6 blocks\n14x14, 1024"),
            ("layer4", 15, "3 blocks\n7x7, 2048"),
            ("Head", 12, "GAP + FC\n41"),
        ], 2.5,
         "Nominal depth 50 (54 with shortcut convs). "
         "53 conv + 1 FC, 53 BN, 16 blocks, 23.59 M params."),
        ("EfficientNet-B0", [
            ("Stem", 8, "3x3/2\n112 px"),
            ("MBConv", 11, "16\nx1"),
            ("MBConv", 11, "24\nx2"),
            ("MBConv", 11, "40\nx2"),
            ("MBConv", 11, "80\nx3"),
            ("MBConv", 11, "112\nx3"),
            ("MBConv", 11, "192\nx4"),
            ("Head", 8, "320\nFC 41"),
        ], 1.1,
         "7 stages, 16 MBConv blocks. "
         "81 conv, 49 BN, 1 FC, 337 modules, 4.06 M params."),
        ("ViT-B/16 and DINOv2", [
            ("Patch embed", 18, "16 or 14 px\n196 or 256 tokens"),
            ("Transformer", 20, "12 blocks\nMSA + MLP"),
            ("CLS + norm", 16, "768 or 384\ndim"),
            ("Linear head", 15, "41\nclasses"),
        ], 3.0,
         "ViT-B/16: 768 dim, 12 heads, 85.83 M.  "
         "DINOv2-S/14: 384 dim, 6 heads, 22.07 M.  "
         "DINOv2-B/14: 768 dim, 12 heads, 86.61 M."),
        ("YOLOv8s", [
            ("Backbone", 22, "4 C2f stages\n+ SPPF"),
            ("Neck", 20, "PAN-FPN\nupsample + concat"),
            ("Head", 20, "3 scales\n64 / 32 / 16"),
            ("Output", 18, "boxes +\nconfidence"),
        ], 3.0,
         "225 modules, 64 conv, 57 BN, 20 blocks. "
         "11.14 M params, 18.20 GFLOPs at 512 px."),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(9.0, 8.6))
    for ax, (title, boxes, gap, note) in zip(axes, rows):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 24)
        ax.axis("off")
        ax.text(1.0, 21.5, title, ha="left", va="center", fontsize=10.0,
                weight="bold", color="#1f2f45")
        total = sum(w for _, w, _ in boxes) + gap * (len(boxes) - 1)
        x = (100 - total) / 2
        for i, (label, w, sub) in enumerate(boxes):
            _box(ax, x, 5.8, w, 10.5, label, (sub,),
                 title_size=8.2, line_size=7.2)
            if i < len(boxes) - 1:
                _arrow(ax, x + w, 11.0, x + w + gap, 11.0)
            x += w + gap
        ax.text(50, 2.4, note, ha="center", va="center", fontsize=7.6,
                color="#40536b")

    fig.suptitle("Layer structure of the four model families", fontsize=12.5,
                 weight="bold", color="#1f2f45", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "fig_model_blocks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def class_distribution() -> None:
    counts = {}
    for folder in sorted((DATA / "train").iterdir()):
        if folder.is_dir():
            counts[folder.name] = len([p for p in folder.iterdir() if p.is_file()])
    names = sorted(counts, key=counts.get)
    values = [counts[n] for n in names]

    fig, ax = plt.subplots(figsize=(6.6, 7.4))
    ax.barh(range(len(names)), values, color="#41618a", height=0.72)
    ax.set_yticks(range(len(names)), names, fontsize=5.2)
    ax.set_xlabel("training images per class", fontsize=6.5)
    ax.set_title("Class distribution in the 41-class training split", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, max(values) * 1.12)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.01, i, str(v), va="center", fontsize=4.2,
                color="#1f2f45")
    ratio = max(values) / min(values)
    ax.text(0.98, 0.02, f"min {min(values)}  max {max(values)}  ratio {ratio:.1f}x",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#c9d3e0"))
    fig.tight_layout()
    fig.savefig(OUT / "fig_class_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def classifier_ladder() -> None:
    rows = []
    for path in sorted(METRICS.glob("metrics_*.json")):
        d = json.loads(path.read_text())
        rows.append((path.stem.replace("metrics_", ""), d["accuracy"]))
    rows.sort(key=lambda r: r[1])
    labels = [r[0].replace("_all41", "").replace("_lr1e5", "").replace("_colab", "")
              .replace("_", " ") for r in rows]
    values = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    tags = [r[0] for r in rows]
    colors = ["#b9c6d6"] * len(values)
    if "resnet_all41" in tags:
        colors[tags.index("resnet_all41")] = "#41618a"
    bars = ax.barh(range(len(values)), values, color=colors, height=0.7)
    ax.set_yticks(range(len(values)), labels, fontsize=5.2)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("test accuracy (41 classes)", fontsize=6.5)
    ax.set_title("Classifier accuracy on the held-out test split", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    for bar, v, tag in zip(bars, values, tags):
        label = f"{v:.4f}" + ("  (shipped)" if tag == "resnet_all41" else "")
        ax.text(v + 0.004, bar.get_y() + bar.get_height() / 2, label,
                va="center", fontsize=5.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_classifier_ladder.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def robustness() -> None:
    rows = json.loads((ROOT / "outputs" / "robustness" / "robustness.json").read_text())
    by_variant = {r["variant"]: r["map50"] for r in rows}
    clean = by_variant["clean"]
    families = [("gaussian", "Gaussian noise", "#b2453f"),
                ("blur", "Gaussian blur", "#41618a"),
                ("dark", "Darkening", "#8a6a3c"),
                ("jpeg", "JPEG compression", "#4f7a48")]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for key, label, color in families:
        ys = [by_variant.get(f"{key}_s{s}") for s in (1, 2, 3)]
        ax.plot([1, 2, 3], ys, marker="o", linewidth=1.8, color=color, label=label)
    ax.axhline(clean, linestyle="--", color="#777777", linewidth=1.2,
               label=f"clean ({clean:.4f})")
    ax.set_xticks([1, 2, 3], ["severity 1", "severity 2", "severity 3"])
    ax.set_ylabel("mAP@50")
    ax.set_title("Detection accuracy under synthetic corruption", fontsize=12)
    ax.set_ylim(0, 0.65)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_robustness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def confusion_and_montage(device: torch.device, batch: int) -> None:
    ckpt = torch.load(MODELS / "resnet_all41_best.pt", map_location=device,
                      weights_only=False)
    classes = ckpt["classes"]
    net, _, _ = build_model("resnet50", len(classes))
    net.load_state_dict(ckpt["state"])
    net.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize(int(224 * 1.14)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(str(DATA / "test"), transform=tf)
    assert ds.classes == classes, "class order does not match the checkpoint"
    dl = DataLoader(ds, batch_size=batch)

    ys, ps, probs = [], [], []
    with torch.no_grad():
        for x, y in dl:
            logits = net(x.to(device))
            probs += torch.softmax(logits, 1).cpu().tolist()
            ps += logits.argmax(1).cpu().tolist()
            ys += y.tolist()

    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(ys, ps):
        cm[t, p] += 1
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=5.2)
    ax.set_yticks(range(len(classes)), classes, fontsize=5.2)
    ax.set_xlabel("predicted", fontsize=6)
    ax.set_ylabel("true", fontsize=6)
    ax.set_title("ResNet50 confusion matrix, row-normalised (test split)", fontsize=8.5)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if norm[i, j] >= 0.04:
                ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center",
                        fontsize=3.0, color="white" if norm[i, j] > 0.55 else "#1f2f45")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="fraction of true class")
    ax.figure.axes[-1].tick_params(labelsize=4.5)
    ax.figure.axes[-1].yaxis.label.set_size(5.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion_resnet50.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # pick the most confident correct example from six distinct classes
    order = sorted(range(len(ys)), key=lambda i: probs[i][ps[i]], reverse=True)
    chosen, used = [], set()
    for i in order:
        if ys[i] == ps[i] and ys[i] not in used and probs[i][ps[i]] >= 0.90:
            chosen.append(i)
            used.add(ys[i])
        if len(chosen) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.4))
    for ax, i in zip(axes.ravel(), chosen):
        img = plt.imread(ds.samples[i][0])
        ax.imshow(img)
        ax.axis("off")
        true_name = COMMON.get(classes[ys[i]], classes[ys[i]].replace("_", " "))
        pred_name = COMMON.get(classes[ps[i]], classes[ps[i]].replace("_", " "))
        ax.set_title(f"true: {true_name}\npred: {pred_name} ({probs[i][ps[i]]:.2f})",
                     fontsize=5.5)
    fig.suptitle("Correct species predictions on held-out test images", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_predictions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # representative errors: the most confident mistakes, which show the
    # confusions the matrix summarises
    wrong = [i for i in order if ys[i] != ps[i]][:3]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9))
    for ax, i in zip(axes.ravel(), wrong):
        img = plt.imread(ds.samples[i][0])
        ax.imshow(img)
        ax.axis("off")
        true_name = COMMON.get(classes[ys[i]], classes[ys[i]].replace("_", " "))
        pred_name = COMMON.get(classes[ps[i]], classes[ps[i]].replace("_", " "))
        ax.set_title(f"true: {true_name}\npred: {pred_name} ({probs[i][ps[i]]:.2f})",
                     fontsize=5.5, color="#8a4141")
    fig.suptitle("Representative misclassifications", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_predictions_errors.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def detection_examples(device: torch.device) -> None:
    """Three test frames with ground-truth and predicted boxes side by side.

    Frames are chosen by a fixed rule: at least two annotated fish and the
    largest median box area, so the montage shows close-up animals where the
    boxes stay readable at print size.
    """
    from ultralytics import YOLO

    test_root = ROOT / "data" / "processed" / "detection" / "test"
    image_dir = test_root / "images"
    label_dir = test_root / "labels"

    candidates = []
    for path in sorted(image_dir.glob("*")):
        label = label_dir / f"{path.stem}.txt"
        if not label.exists():
            continue
        areas = []
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                areas.append(float(parts[3]) * float(parts[4]))
        if 2 <= len(areas) <= 6:
            areas.sort()
            candidates.append((areas[len(areas) // 2], path))
    candidates.sort(reverse=True)
    picks = [path for _, path in candidates[:3]]

    model = YOLO(str(ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, path in zip(axes, picks):
        image = plt.imread(path)
        ax.imshow(image)
        ax.axis("off")
        height, width = image.shape[:2]

        for line in (label_dir / f"{path.stem}.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            ax.add_patch(Rectangle(((cx - bw / 2) * width, (cy - bh / 2) * height),
                                   bw * width, bh * height, fill=False,
                                   edgecolor="#2f9e44", linewidth=1.5))

        result = model.predict(str(path), imgsz=512, conf=0.25, iou=0.5,
                               device=str(device), verbose=False)[0]
        for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor="#2f6fd0", linewidth=1.4,
                                   linestyle="--"))

    handles = [
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#2f9e44", linewidth=1.5),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#2f6fd0", linewidth=1.4,
                  linestyle="--"),
    ]
    fig.legend(handles, ["ground truth", "YOLOv8s prediction"], loc="lower center",
               ncol=2, frameon=False, fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "fig_detection_gt_pred.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    tasks = {
        "system": system_architecture,
        "blocks": model_blocks,
        "distribution": class_distribution,
        "ladder": classifier_ladder,
        "robustness": robustness,
        "detection": lambda: detection_examples(device),
        "classification": lambda: confusion_and_montage(device, args.batch),
    }

    if args.only:
        names = [name.strip() for name in args.only.split(",") if name.strip()]
        unknown = [name for name in names if name not in tasks]
        if unknown:
            raise SystemExit(f"unknown figure(s): {', '.join(unknown)}")
    else:
        names = list(tasks)

    for name in names:
        tasks[name]()
        print(f"built {name}")
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    main()
