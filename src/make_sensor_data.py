"""Generate a simulated pond sensor table for the water-quality model.

Real paired sensor-plus-fish-count data does not exist for the study ponds,
so this script creates a realistic table with documented ranges and a known
dependence of fish abundance on dissolved oxygen, pH, temperature, turbidity
and ammonia. The file header states SIMULATED. Downstream scripts treat it
as simulated throughout.

Usage
-----
python src/make_sensor_data.py --sites 6 --days 60 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "water"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sites", type=int, default=6)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    for site in range(args.sites):
        base_temp = rng.uniform(24, 30)
        base_ph = rng.uniform(6.8, 8.2)
        for day in range(args.days):
            temp = base_temp + rng.normal(0, 1.2)
            ph = np.clip(base_ph + rng.normal(0, 0.15), 6.0, 9.0)
            do = np.clip(8.5 - 0.12 * (temp - 25) + rng.normal(0, 0.5), 3.0, 12.0)
            turb = np.clip(rng.lognormal(2.2, 0.7), 2, 120)
            nh3 = np.clip(rng.lognormal(-2.5, 0.8), 0.005, 2.0)
            score = (0.45 * (do - 3) - 0.9 * abs(ph - 7.5) - 0.35 * nh3
                     - 0.004 * turb - 0.06 * abs(temp - 27.5) + rng.normal(0, 0.35))
            count = int(np.clip(round(18 + 9 * score), 0, 45))
            rows.append({"site": f"site_{site + 1}", "day": day + 1,
                         "temperature": round(float(temp), 2), "ph": round(float(ph), 2),
                         "dissolved_oxygen": round(float(do), 2),
                         "turbidity": round(float(turb), 1), "ammonia": round(float(nh3), 3),
                         "fish_count": count})

    df = pd.DataFrame(rows)
    (OUT / "sensor.csv").write_text("# SIMULATED DATA - see src/make_sensor_data.py\n" + df.to_csv(index=False))
    print(f"rows={len(df)} sites={args.sites} days={args.days}")
    print(df.describe().round(2).to_string())
    print("saved:", OUT / "sensor.csv")


if __name__ == "__main__":
    main()
