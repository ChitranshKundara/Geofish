"""Train the species classifier with transfer learning.

Backbones: ResNet18/50 and EfficientNet-B0 with ImageNet weights, ViT-B/16
and the DINOv2 sizes through timm, and a small CNN trained from scratch as
a baseline. Training has two phases: a linear probe with the backbone frozen,
then full fine-tuning at a lower learning rate. The best checkpoint is chosen
on validation accuracy with early stopping.

Usage
-----
python src/train_classifier.py --model resnet50 --epochs 15 --batch 16 --device auto
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "classification_all41"
OUT = ROOT / "models" / "classification"

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50", choices=["resnet50", "resnet18", "efficientnet_b0", "vit_b_16", "scratch",
                                                          "dinov2_s14", "dinov2_s14_reg", "dinov2_b14", "dinov2_b14_reg", "dinov2_l14"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fine-lr", type=float, default=1e-4)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--data", default=None, help="dataset root (default: data/processed/classification_all41)")
    p.add_argument("--tag", default=None, help="output filename tag (default: model name)")
    p.add_argument("--augment", default="base", choices=["base", "strong"],
                   help="strong: heavy color/lighting jitter for studio-photo robustness")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_data(arg: str | None) -> Path:
    return Path(arg) if arg else DATA


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(name, str) and name.isdigit():
        return torch.device(f"cuda:{name}")
    return torch.device(name)


class ScratchCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class TimmBackbone(nn.Module):
    """DINOv2 (and family) feature extractor with a linear species head."""

    def __init__(self, timm_name: str, num_classes: int) -> None:
        super().__init__()
        import timm
        self.backbone = timm.create_model(timm_name, pretrained=True, num_classes=0,
                                          dynamic_img_size=True)
        self.head = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


DINOV2 = {
    "dinov2_s14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_s14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2_b14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_b14_reg": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2_l14": "vit_large_patch14_dinov2.lvd142m",
}


def build_model(name: str, num_classes: int) -> tuple[nn.Module, list[nn.Parameter], list[nn.Parameter]]:
    if name == "scratch":
        net = ScratchCNN(num_classes)
        return net, list(net.parameters()), []
    if name in DINOV2:
        net = TimmBackbone(DINOV2[name], num_classes)
        return net, list(net.head.parameters()), list(net.backbone.parameters())
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        head_params = list(net.fc.parameters())
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name == "vit_b_16":
        net = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        head_params = list(net.heads.parameters())
        net.heads[0] = nn.Linear(net.heads[0].in_features, num_classes)
    elif name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        head_params = list(net.fc.parameters())
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    else:
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        head_params = list(net.classifier.parameters())
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    backbone = [p for n, p in net.named_parameters() if "fc" not in n and "classifier" not in n and "heads" not in n]
    if "resnet" in name:
        head = list(net.fc.parameters())
    elif "vit" in name:
        head = list(net.heads.parameters())
    else:
        head = list(net.classifier.parameters())
    return net, head, backbone


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    data_root = resolve_data(args.data)
    otag = args.tag or args.model
    OUT.mkdir(parents=True, exist_ok=True)

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if args.augment == "strong":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(args.imgsz, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.5, 0.5, 0.4, 0.1),
            transforms.RandomGrayscale(p=0.08),
            transforms.GaussianBlur(3, sigma=(0.1, 1.5)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(args.imgsz, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(args.imgsz * 1.14)),
        transforms.CenterCrop(args.imgsz),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(str(data_root / "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(str(data_root / "val"), transform=eval_tf)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)
    print("classes:", train_ds.classes)
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}")

    net, head_params, backbone_params = build_model(args.model, len(train_ds.classes))
    net.to(device)
    # class-balanced loss: every class gets equal voice regardless of count
    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(train_ds.classes)).float()
    weights = counts.sum() / (len(train_ds.classes) * counts.clamp(min=1))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    print("class weights:", [round(float(w), 2) for w in weights])

    def run_phase(epochs: int, params, lr: float, start_epoch: int, best_acc: float, bad: int):
        opt = torch.optim.AdamW(params, lr=lr)
        history = []
        for epoch in range(start_epoch, start_epoch + epochs):
            net.train()
            total, correct, loss_sum = 0, 0, 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                out = net(x)
                loss = criterion(out, y)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(x)
                total += len(x)
                correct += (out.argmax(1) == y).sum().item()
            net.eval()
            vt, vc = 0, 0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(device), y.to(device)
                    vc += (net(x).argmax(1) == y).sum().item()
                    vt += len(x)
            vacc = vc / max(vt, 1)
            history.append({"epoch": epoch + 1, "train_loss": round(loss_sum / max(total, 1), 4),
                            "train_acc": round(correct / max(total, 1), 4), "val_acc": round(vacc, 4)})
            print(f"epoch {epoch + 1}: loss={history[-1]['train_loss']} "
                  f"train_acc={history[-1]['train_acc']} val_acc={vacc:.4f}")
            if vacc > best_acc:
                best_acc = vacc
                bad = 0
                torch.save({"model": args.model, "classes": train_ds.classes,
                            "state": net.state_dict(), "val_acc": vacc},
                           OUT / f"{otag}_best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"early stop at epoch {epoch + 1}")
                    return history, epoch + 1, best_acc, bad
        return history, start_epoch + epochs, best_acc, bad

    t0 = time.time()
    hist = OUT / f"{otag}_history.csv"
    all_rows: list[dict] = []
    best_acc, bad, done = 0.0, 0, 0

    if backbone_params:
        for p in backbone_params:
            p.requires_grad = False
        rows, done, best_acc, bad = run_phase(min(args.freeze_epochs, args.epochs), head_params, args.lr, 0, best_acc, bad)
        all_rows += rows
        for p in backbone_params:
            p.requires_grad = True
    remaining = args.epochs - done
    if remaining > 0:
        params = list(net.parameters()) if not backbone_params else (
            [{"params": backbone_params, "lr": args.fine_lr}, {"params": head_params, "lr": args.fine_lr}])
        rows, _, _, _ = run_phase(remaining, params, args.fine_lr, done, best_acc, bad)
        all_rows += rows

    ckpt = torch.load(OUT / f"{otag}_best.pt", map_location=device, weights_only=False)
    net.load_state_dict(ckpt["state"])
    torch.save({"model": args.model, "classes": train_ds.classes,
                "state": net.state_dict(), "val_acc": ckpt["val_acc"]},
               OUT / f"{otag}_last.pt")
    with open(hist, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    (OUT / f"{otag}_meta.json").write_text(json.dumps(
        {"model": args.model, "classes": train_ds.classes, "val_acc": round(float(ckpt['val_acc']), 4),
         "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print("saved:", OUT / f"{otag}_best.pt", f"val_acc={ckpt['val_acc']:.4f}")


if __name__ == "__main__":
    main()
