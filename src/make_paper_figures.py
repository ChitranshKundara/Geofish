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


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", color="#eef3f8", edge="#41618a"):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                               linewidth=1.2, edgecolor=edge, facecolor=color)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2 + (0.16 if sub else 0), title, ha="center",
                va="center", fontsize=7.4, weight="bold", color="#1f2f45")
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.22, sub, ha="center", va="center",
                    fontsize=5.4, color="#40536b")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.1,
                                     color="#41618a"))

    box(0.15, 1.65, 1.35, 1.15, "Input", "image or video")
    box(1.85, 1.65, 1.55, 1.15, "Preprocess", "denoise, resize,\nnormalize")
    box(3.75, 1.65, 1.75, 1.15, "YOLOv8 detector", "single class: fish", "#e8f0e6", "#4f7a48")
    box(5.85, 1.65, 1.55, 1.15, "Crop", "one per box")
    box(7.75, 1.65, 1.95, 1.15, "Species classifier", "41 classes", "#f3ecdf", "#8a6a3c")
    box(10.05, 1.65, 1.8, 1.15, "Species", "label + confidence", "#f7e9e9", "#8a4141")

    box(3.75, 0.15, 1.75, 1.0, "BoT-SORT tracker", "track identity", "#e8f0e6", "#4f7a48")
    box(5.85, 0.15, 1.55, 1.0, "Count", "distinct tracks", "#f7e9e9", "#8a4141")

    box(7.75, 0.15, 1.95, 1.0, "Density", "areal, volumetric", "#f7e9e9", "#8a4141")
    box(10.05, 0.15, 1.8, 1.0, "GIS map", "site distribution", "#f7e9e9", "#8a4141")

    for x1, x2 in [(1.50, 1.85), (3.40, 3.75), (5.50, 5.85), (7.40, 7.75), (9.70, 10.05)]:
        arrow(x1, 2.22, x2, 2.22)
    arrow(4.62, 1.65, 4.62, 1.15)
    arrow(5.50, 0.65, 5.85, 0.65)
    arrow(7.40, 0.65, 7.75, 0.65)
    arrow(9.70, 0.65, 10.05, 0.65)

    ax.text(6.0, 4.25, "GeoFish-AI pipeline", ha="center", fontsize=9.5, weight="bold",
            color="#1f2f45")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pipeline.png", dpi=220, bbox_inches="tight")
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
        "pipeline": architecture,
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
