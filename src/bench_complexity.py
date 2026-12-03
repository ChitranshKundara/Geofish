"""Measure parameters, FLOPs, latency and peak VRAM for every model.

All measurements follow one protocol so the numbers are comparable: fp32,
batch 1, 224 px for classifiers and 512 px for detectors (the training
resolution). Each model is warmed up for 10 iterations and then timed for 50;
the median and 95th percentile are reported.

FLOPs are read from PyTorch's built-in counter, so no extra dependency is
needed.

Memory is released between models. The fixed CUDA context (about 8 MB) is
subtracted from peak VRAM, and `vram_before_mb` records what was already
resident, so a contaminated run shows up in the JSON instead of inflating a
row silently.

Usage
-----
python src/bench_complexity.py --device 0
python src/bench_complexity.py --device 0 --group det   # detectors only
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "complexity.json"
RUNS = ROOT / "runs" / "detect"

# classifier tags included in the complexity table
CLF = ["scratch_all41_s42", "resnet18_all41_s42", "resnet_all41", "effnet_all41_s42",
       "vit_all41_s42", "dinov2_s14_lr1e5_all41", "dinov2_s14_reg_lr1e5_all41",
       "dinov2_b14_colab"]

# detector runs included in the complexity table
DET = ["fish_yolov8n_s42", "fish_yolov8s", "fish_yolov8m"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0")
    p.add_argument("--clf-imgsz", type=int, default=224)
    p.add_argument("--det-imgsz", type=int, default=512)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--group", default="all", choices=["all", "clf", "det"],
                   help="benchmark only classifiers or only detectors (fast re-runs)")
    p.add_argument("--out", default=str(OUT))
    return p.parse_args()


def count_flops(fn, sample: torch.Tensor) -> float:
    """GFLOPs for one forward pass, via torch's dispatch-level counter."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        fn(sample)
    return counter.get_total_flops() / 1e9


def timed(fn, sample: torch.Tensor, warmup: int, iters: int) -> dict:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn(sample)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(sample)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "latency_ms_p50": round(statistics.median(times), 2),
        "latency_ms_p95": round(times[int(0.95 * (len(times) - 1))], 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }


def release() -> None:
    """Drop cached allocations between models.

    Without this, the previous model stays resident (a local variable still
    references it), and peak_vram_mb for the next model silently reports
    "this model + the last one". That produced detector rows ~93 MB too high
    in the first complexity run.
    """
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def bench_classifier(net: torch.nn.Module, imgsz: int, device: torch.device, args) -> dict:
    # record whatever was already resident, so a contaminated measurement is
    # visible in the saved JSON
    before = torch.cuda.memory_allocated() / 2**20 if device.type == "cuda" else 0.0
    net.to(device).eval()
    n_all = sum(p.numel() for p in net.parameters())
    n_grad = sum(p.numel() for p in net.parameters() if p.requires_grad)
    sample = torch.zeros(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        gflops = count_flops(net, sample)
        t = timed(net, sample, args.warmup, args.iters)
    # drop the fixed CUDA-context allocation so the column is the model's own footprint
    t["peak_vram_mb"] = round(t["peak_vram_mb"] - before, 1)
    return {
        "params_m": round(n_all / 1e6, 2),
        "params_trainable_m": round(n_grad / 1e6, 2),
        "gflops": round(gflops, 2),
        "imgsz": imgsz,
        "vram_before_mb": round(before, 1),
        **t,
        "throughput_fps": round(1000.0 / t["latency_ms_p50"], 1),
    }


def main() -> None:
    args = parse_args()
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from train_classifier import build_model

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out)

    # a --group run must not wipe the other half of the table: start from the
    # previous file and replace only the section being re-measured
    if out_path.exists() and args.group != "all":
        results: dict = json.loads(out_path.read_text())
        results.setdefault("classifiers", {})
        results.setdefault("detectors", {})
    else:
        results = {"classifiers": {}, "detectors": {}}
    results["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    results["torch"] = torch.__version__

    if args.group in ("all", "clf"):
        results["classifiers"] = {}
        for tag in CLF:
            w = ROOT / "models" / "classification" / f"{tag}_best.pt"
            if not w.exists():
                print(f"skip {tag}: no weights")
                continue
            # the checkpoint records its own arch and class order, so never guess:
            # a mismatched arch here would print a real-looking wrong parameter count
            ckpt = torch.load(w, map_location="cpu", weights_only=False)
            model_name = ckpt.get("model", tag)
            # bind the returned parameter lists explicitly; leaving them on "_"
            # keeps the last classifier alive and inflates the detector VRAM figures
            net, head, backbone = build_model(model_name, len(ckpt["classes"]))
            del head, backbone
            results["classifiers"][tag] = {"arch": model_name,
                                           **bench_classifier(net, args.clf_imgsz, device, args)}
            print(tag, results["classifiers"][tag])
            del net, ckpt
            release()

    # detectors: ultralytics counts its own FLOPs, reuse them rather than re-deriving
    if args.group in ("all", "det"):
        try:
            from ultralytics import YOLO
        except ImportError:
            YOLO = None
            print("ultralytics missing, skipping detectors")
        if YOLO is not None:
            det: dict = {}
            for run in DET:
                w = RUNS / run / "weights" / "best.pt"
                if not w.exists():
                    print(f"skip {run}: no weights")
                    continue
                y = YOLO(str(w))
                n_all = sum(p.numel() for p in y.model.parameters())
                before = torch.cuda.memory_allocated() / 2**20 if device.type == "cuda" else 0.0
                sample = torch.zeros(1, 3, args.det_imgsz, args.det_imgsz, device=device)
                y.model.to(device).eval()
                with torch.no_grad():
                    gflops = count_flops(y.model, sample)
                def fwd(x):
                    with torch.no_grad():
                        y.model(x)
                t = timed(fwd, sample, args.warmup, args.iters)
                t["peak_vram_mb"] = round(t["peak_vram_mb"] - before, 1)
                det[run] = {"params_m": round(n_all / 1e6, 2),
                            "gflops": round(gflops, 2), "imgsz": args.det_imgsz,
                            "vram_before_mb": round(before, 1),
                            **t, "throughput_fps": round(1000.0 / t["latency_ms_p50"], 1)}
                print(run, det[run])
                del y, fwd, sample
                release()
            results["detectors"] = det

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("saved:", out_path)


if __name__ == "__main__":
    main()
