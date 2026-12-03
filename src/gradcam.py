"""Grad-CAM attention figures showing where the classifier looks.

Takes one test image per class, backpropagates the top class score to the
last convolutional layer, and overlays the heatmap. Save to
outputs/classifier_metrics/gradcam_<class>.png.

Usage
-----
python src/gradcam.py --tag resnet_all41
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_classifier import build_model, resolve_device

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "classifier_metrics"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="resnet_all41")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt = torch.load(ROOT / "models" / "classification" / f"{args.tag}_best.pt",
                      map_location=device, weights_only=False)
    net, _, _ = build_model(ckpt.get("model", "resnet50"), len(ckpt["classes"]))
    net.load_state_dict(ckpt["state"])
    net.to(device).eval()

    target_layer = net.layer4[-1] if hasattr(net, "layer4") else net.features[-1]
    acts, grads = {}, {}

    def fwd(m, i, o):
        acts["v"] = o
    target_layer.register_forward_hook(fwd)

    from torchvision import transforms
    tf = transforms.Compose([transforms.ToPILImage(), transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    data_root = ROOT / "data" / "processed" / "classification_norm" / "test"

    for cls in ckpt["classes"]:
        files = sorted((data_root / cls).glob("*"))
        if not files:
            continue
        bgr = cv2.imread(str(files[0]))
        x = tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        x.requires_grad_()
        out = net(x)
        pred = int(out.argmax(1))
        net.zero_grad()
        g = torch.autograd.grad(out[0, pred], acts["v"])[0]
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts["v"]).sum(1)).squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
        cam = cv2.resize(cam, (224, 224))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
        overlay = (0.55 * rgb + 0.45 * cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)).astype(np.uint8)
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        ax[0].imshow(rgb)
        ax[0].set_title("input")
        ax[1].imshow(cam, cmap="jet")
        ax[1].set_title("attention")
        ax[2].imshow(overlay)
        ax[2].set_title(f"{cls} {float(out.softmax(1)[0, pred]):.2f}")
        for a in ax:
            a.axis("off")
        fig.suptitle(f"Grad-CAM — predicted {ckpt['classes'][pred]} (true: {cls})")
        fig.tight_layout()
        fig.savefig(OUT / f"gradcam_{cls}.png", dpi=120)
        plt.close(fig)
    print("saved gradcam figures ->", OUT)


if __name__ == "__main__":
    main()
