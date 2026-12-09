"""Inventory the layer structure of every model in the paper.

The paper compares eight classifier families and three YOLOv8 detector
sizes. This script instantiates the same architectures the training code
builds, counts their layers under several definitions, and records the
per-stage output shapes. It writes `outputs/model_layers.json` and prints a
markdown summary that can be pasted into the report.

No weights are downloaded and no GPU is used: the counts depend only on the
architecture, not on the trained values.

Usage
-----
python src/model_layers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from train_classifier import DINOV2, ScratchCNN, TimmBackbone

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "model_layers.json"

NUM_CLASSES = 41
CLASSIFIER_PX = 224
DETECTOR_PX = 512

CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
NORM = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d)
ATTENTION_NAMES = {"MultiheadAttention", "Attention", "SelfAttention"}
BLOCK_NAMES = {"BasicBlock", "Bottleneck", "Block", "EncoderBlock", "MBConv",
               "C2f", "C3", "BottleneckCSP", "SPPF", "SPP", "Detect"}


def build_classifier(name: str) -> nn.Module:
    """Instantiate one classifier without pretrained weights."""
    if name == "scratch":
        return ScratchCNN(NUM_CLASSES)
    if name in DINOV2:
        return TimmBackbone(DINOV2[name], NUM_CLASSES)
    if name == "resnet18":
        from torchvision import models
        net = models.resnet18(weights=None, num_classes=NUM_CLASSES)
    elif name == "resnet50":
        from torchvision import models
        net = models.resnet50(weights=None, num_classes=NUM_CLASSES)
    elif name == "efficientnet_b0":
        from torchvision import models
        net = models.efficientnet_b0(weights=None, num_classes=NUM_CLASSES)
    elif name == "vit_b_16":
        from torchvision import models
        net = models.vit_b_16(weights=None, num_classes=NUM_CLASSES)
    else:
        raise ValueError(name)
    return net


DETECTOR_CKPT = {
    "n": ROOT / "runs" / "detect" / "fish_yolov8n_s42" / "weights" / "best.pt",
    "s": ROOT / "runs" / "detect" / "fish_yolov8s" / "weights" / "best.pt",
    "m": ROOT / "runs" / "detect" / "fish_yolov8m" / "weights" / "best.pt",
}


def build_detector(size: str) -> nn.Module:
    """Instantiate a YOLOv8 detector.

    The shipped checkpoint is preferred because its detection head matches the
    trained model exactly. If the checkpoint is absent (weights are release
    assets, not committed), the architecture is rebuilt from the bundled yaml
    with one class, which reproduces the same layer structure.
    """
    ckpt = DETECTOR_CKPT[size]
    if ckpt.exists():
        from ultralytics import YOLO
        net = YOLO(str(ckpt)).model
    else:
        from ultralytics.nn.tasks import DetectionModel
        net = DetectionModel(f"yolov8{size}.yaml", nc=1, verbose=False)
    net.eval()
    return net


def count_layers(model: nn.Module) -> dict:
    leaves = [m for m in model.modules() if not list(m.children())]
    conv = sum(isinstance(m, CONV) for m in model.modules())
    linear = sum(isinstance(m, nn.Linear) for m in model.modules())
    norm = sum(isinstance(m, NORM) for m in model.modules())
    attention = sum(type(m).__name__ in ATTENTION_NAMES for m in model.modules())
    blocks = sum(type(m).__name__ in BLOCK_NAMES for m in model.modules())
    relu = sum(isinstance(m, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.Hardswish))
               for m in model.modules())
    pool = sum(isinstance(m, (nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AvgPool2d))
               for m in model.modules())
    dropout = sum(isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in model.modules())
    params = sum(p.numel() for p in model.parameters())
    return {
        "params_m": round(params / 1e6, 2),
        "total_modules": sum(1 for _ in model.modules()),
        "conv": conv,
        "linear": linear,
        "norm": norm,
        "attention": attention,
        "blocks": blocks,
        "activation": relu,
        "pool": pool,
        "dropout": dropout,
        "leaf_modules": len(leaves),
        "weight_layers": conv + linear,
        "weighted_layers": conv + linear + norm + attention,
    }


def stage_shapes(root: nn.Module, input_shape, runner=None) -> list[dict]:
    """Run one dummy input through `root` and record each child's output shape.

    `runner` lets an outer module drive the forward pass while the hooks sit on
    `root`. YOLO needs this because its detection head reads saved intermediate
    outputs instead of a plain Sequential forward.
    """
    shapes: list[tuple[str, tuple | None]] = []
    hooks = []

    for name, child in root.named_children():
        def hook(_module, _inp, out, name=name):
            if isinstance(out, torch.Tensor):
                shape = tuple(out.shape[1:])
            elif isinstance(out, (list, tuple)) and out and isinstance(out[0], torch.Tensor):
                shape = tuple(out[0].shape[1:])
            elif isinstance(out, dict):
                first = next((v for v in out.values() if isinstance(v, torch.Tensor)), None)
                shape = tuple(first.shape[1:]) if first is not None else None
            else:
                shape = None
            shapes.append((name, shape))

        hooks.append(child.register_forward_hook(hook))

    root.eval()
    with torch.no_grad():
        (runner or root)(torch.zeros(1, *input_shape))
    for h in hooks:
        h.remove()
    return [{"stage": n, "output": list(s) if s else None} for n, s in shapes]


def describe(name: str, model: nn.Module, input_shape, note: str,
             stage_root: nn.Module | None = None, runner=None) -> dict:
    counts = count_layers(model)
    counts.update({
        "name": name,
        "input": list(input_shape),
        "note": note,
        "stages": stage_shapes(stage_root or model, input_shape, runner=runner),
    })
    if isinstance(model, TimmBackbone):
        counts["embed_dim"] = model.backbone.embed_dim
        counts["depth"] = len(model.backbone.blocks)
        counts["heads"] = model.backbone.blocks[0].attn.num_heads
    return counts


def fmt(value: int | float) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def print_table(rows: list[dict]) -> None:
    header = ("Model", "Params (M)", "Conv", "Linear", "Norm", "Attn", "Blocks",
              "Conv+FC", "Weighted", "Leaves", "Modules")
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    for r in rows:
        print(f"| {r['name']} | {fmt(r['params_m'])} | {r['conv']} | {r['linear']} | "
              f"{r['norm']} | {r['attention']} | {r['blocks']} | {r['weight_layers']} | "
              f"{r['weighted_layers']} | {r['leaf_modules']} | {r['total_modules']} |")


def main() -> None:
    classifier_names = [
        ("scratch", "Scratch CNN", "four conv stages, global pool, linear head"),
        ("resnet18", "ResNet18", "ImageNet-style residual network, 41-class head"),
        ("resnet50", "ResNet50", "bottleneck residual network, 41-class head"),
        ("efficientnet_b0", "EfficientNet-B0", "compound-scaled MBConv network"),
        ("vit_b_16", "ViT-B/16", "supervised ImageNet transformer, 16 px patches"),
        ("dinov2_s14", "DINOv2-S/14", "ViT-S/14 self-supervised backbone, linear head"),
        ("dinov2_s14_reg", "DINOv2-S/14-reg", "ViT-S/14 with four register tokens"),
        ("dinov2_b14", "DINOv2-B/14", "ViT-B/14 self-supervised backbone, linear head"),
    ]

    classifiers = []
    for key, label, note in classifier_names:
        print(f"building {label}", flush=True)
        net = build_classifier(key)
        root = net.backbone if isinstance(net, TimmBackbone) else net
        classifiers.append(describe(label, net, (3, CLASSIFIER_PX, CLASSIFIER_PX), note,
                                    stage_root=root))
        del net

    detectors = []
    for size, label in (("n", "YOLOv8n"), ("s", "YOLOv8s"), ("m", "YOLOv8m")):
        print(f"building {label}", flush=True)
        net = build_detector(size)
        detectors.append(describe(label, net, (3, DETECTOR_PX, DETECTOR_PX),
                                  "single-class fish detector, three output scales",
                                  stage_root=net.model, runner=net))
        del net

    payload = {
        "classifier_input_px": CLASSIFIER_PX,
        "detector_input_px": DETECTOR_PX,
        "num_classes": NUM_CLASSES,
        "classifiers": classifiers,
        "detectors": detectors,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nClassifiers\n")
    print_table(classifiers)
    print("\nDetectors\n")
    print_table(detectors)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
