"""Collapse repeated complexity runs into one table.

Latency on the 4 GB GPU drifts with clock and thermal state by up to about
25% between processes, while parameters, GFLOPs and peak VRAM are
deterministic. The table therefore reports the median of repeated runs with
the observed min-max range.

Usage
-----
python src/summarise_complexity.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FILES = [OUT / "complexity.json", OUT / "complexity_run2.json", OUT / "complexity_run3.json"]


def load() -> list[dict]:
    return [json.loads(p.read_text()) for p in FILES if p.exists()]


def main() -> None:
    runs = load()
    if not runs:
        raise SystemExit("no complexity runs found")
    summary: dict = {"runs": len(runs), "device": runs[0]["device"], "classifiers": {}, "detectors": {}}

    for group in ("classifiers", "detectors"):
        tags = [t for t in runs[0][group] if all(t in r[group] for r in runs)]
        for tag in tags:
            rows = [r[group][tag] for r in runs]
            lat = [r["latency_ms_p50"] for r in rows]
            summary[group][tag] = {
                "params_m": rows[0]["params_m"],
                "gflops": rows[0]["gflops"],
                "imgsz": rows[0]["imgsz"],
                "peak_vram_mb": rows[0]["peak_vram_mb"],
                "latency_ms_median": round(statistics.median(lat), 2),
                "latency_ms_min": round(min(lat), 2),
                "latency_ms_max": round(max(lat), 2),
                "fps_median": round(1000.0 / statistics.median(lat), 1),
            }

    (OUT / "complexity_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"{'model':<28}{'params':>8}{'GFLOPs':>8}{'VRAM MB':>9}{'p50 ms':>9}{'range':>14}{'fps':>7}")
    for group in ("classifiers", "detectors"):
        for tag, m in summary[group].items():
            print(f"{tag:<28}{m['params_m']:>8.2f}{m['gflops']:>8.2f}{m['peak_vram_mb']:>9.1f}"
                  f"{m['latency_ms_median']:>9.2f}{m['latency_ms_min']:>7.1f}-{m['latency_ms_max']:<6.1f}"
                  f"{m['fps_median']:>7.1f}")
    print("saved:", OUT / "complexity_summary.json")


if __name__ == "__main__":
    main()
