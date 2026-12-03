"""Score a trained species classifier on the held-out test split.

Reports accuracy, macro/micro precision, recall, F1 and a confusion-matrix
figure, and writes them to outputs/classifier_metrics/.

Usage
-----
python src/evaluate_classifier.py --model resnet50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_classifier import ScratchCNN, build_model, resolve_device

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "classification_all41"
MODELS = ROOT / "models" / "classification"
OUT = ROOT / "outputs" / "classifier_metrics"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--device", default="auto")
    p.add_argument("--data", default=None, help="dataset root (default: data/processed/classification_all41)")
    p.add_argument("--tag", default=None, help="weights/metrics tag (default: model name)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data) if args.data else DATA
    tag = args.tag or args.model
    OUT.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    ckpt = torch.load(MODELS / f"{tag}_best.pt", map_location=device, weights_only=False)
    classes: list[str] = ckpt["classes"]

    tf = transforms.Compose([
        transforms.Resize(int(args.imgsz * 1.14)),
        transforms.CenterCrop(args.imgsz),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(str(data_root / "test"), transform=tf)
    dl = DataLoader(test_ds, batch_size=args.batch)
    assert test_ds.classes == classes, f"class order changed: {test_ds.classes} vs {classes}"

    net, _, _ = build_model(args.model, len(classes))
    net.load_state_dict(ckpt["state"])
    net.to(device).eval()

    ys, ps, prob_rows = [], [], []
    with torch.no_grad():
        for x, y in dl:
            logits = net(x.to(device))
            prob_rows += torch.softmax(logits, 1).cpu().tolist()
            ps += logits.argmax(1).cpu().tolist()
            ys += y.tolist()

    cm = confusion_matrix(ys, ps, labels=list(range(len(classes))))
    try:
        auroc = round(float(roc_auc_score(ys, prob_rows, multi_class="ovr", average="macro")), 4)
    except ValueError:
        auroc = None
    metrics = {
        "model": args.model,
        "images": len(ys),
        "accuracy": round(float(accuracy_score(ys, ps)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(ys, ps)), 4),
        "mcc": round(float(matthews_corrcoef(ys, ps)), 4),
        "auroc_ovr_macro": auroc,
        "macro_precision": round(float(precision_score(ys, ps, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(ys, ps, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(ys, ps, average="macro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(ys, ps, average="micro", zero_division=0)), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in
                         zip(classes, f1_score(ys, ps, average=None, zero_division=0))},
    }
    (OUT / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{tag}.png", dpi=150)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
