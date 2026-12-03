"""Fit water-quality models on the simulated sensor table.

Two models on the same split: a Random Forest regressor (with feature
importances) and a small Keras MLP. Metrics are MAE, RMSE and R2 on a
held-out 20% split. Everything is labelled simulated in outputs.

Usage
-----
python src/train_water_quality.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "water" / "sensor.csv"
OUT = ROOT / "outputs" / "water_metrics"
MODELS = ROOT / "models" / "water"

FEATURES = ["temperature", "ph", "dissolved_oxygen", "turbidity", "ammonia"]
TARGET = "fish_count"


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"mae": round(float(mean_absolute_error(y, p)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "r2": round(float(r2_score(y, p)), 4)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, comment="#")
    X = df[FEATURES].to_numpy(float)
    y = df[TARGET].to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    prf = rf.predict(Xte)

    import tensorflow as tf
    tf.random.set_seed(42)
    mu, sigma = Xtr.mean(0), Xtr.std(0) + 1e-9
    mlp = tf.keras.Sequential([tf.keras.layers.Input((len(FEATURES),)),
                               tf.keras.layers.Dense(64, activation="relu"),
                               tf.keras.layers.Dense(32, activation="relu"),
                               tf.keras.layers.Dense(1)])
    mlp.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    mlp.fit((Xtr - mu) / sigma, ytr, epochs=80, batch_size=16, verbose=0,
            validation_split=0.15,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    pmlp = mlp.predict((Xte - mu) / sigma, verbose=0).ravel()
    mlp.save(MODELS / "mlp.keras")
    np.savez(MODELS / "mlp_norm.npz", mu=mu, sigma=sigma)

    import pickle
    (MODELS / "rf.pkl").write_bytes(pickle.dumps(rf))

    result = {"rows": len(df), "simulated": True,
              "random_forest": metrics(yte, prf), "mlp": metrics(yte, pmlp),
              "rf_importances": {f: round(float(v), 4) for f, v in zip(FEATURES, rf.feature_importances_)}}
    (OUT / "metrics_water.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(FEATURES, rf.feature_importances_)
    ax.set_title("RF feature importances (SIMULATED DATA)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUT / "rf_importances.png", dpi=150)


if __name__ == "__main__":
    main()
