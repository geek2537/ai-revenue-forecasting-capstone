#!/usr/bin/env python
"""Compare a naive baseline with two supervised 30-day revenue models."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cslib import engineer_features, fetch_ts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")
DATA_DIR = os.path.join(BASE_DIR, "cs-train")


def _scores(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def compare(country: str = "all", data_dir: str = DATA_DIR) -> dict:
    os.makedirs(FIGURE_DIR, exist_ok=True)
    series = fetch_ts(data_dir)
    X, y, dates = engineer_features(series[country], training=True)
    split = TimeSeriesSplit(n_splits=3)
    train_idx, test_idx = list(split.split(X))[-1]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    dates_test = dates[test_idx]

    baseline = X_test["previous_28"].to_numpy() * (30.0 / 28.0)
    candidates = {
        "baseline_scaled_28d": baseline,
        "ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=3.0))]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=80, max_depth=12, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }

    predictions = {"baseline_scaled_28d": baseline}
    metrics = {"baseline_scaled_28d": _scores(y_test, baseline)}
    for name, estimator in candidates.items():
        if name == "baseline_scaled_28d":
            continue
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        predictions[name] = pred
        metrics[name] = _scores(y_test, pred)

    ranked = sorted(metrics.items(), key=lambda item: item[1]["rmse"])
    winner = ranked[0][0]

    names = list(metrics)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, [metrics[name]["rmse"] for name in names], color=["#7f7f7f", "#2e75b6", "#548235", "#c45911"])
    ax.set_ylabel("RMSE")
    ax.set_title("Model comparison vs naive 28-day baseline")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    bar_path = os.path.join(FIGURE_DIR, "model_vs_baseline.png")
    fig.savefig(bar_path, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates_test, y_test, label="Actual", color="#1f4e79")
    ax.plot(dates_test, predictions["baseline_scaled_28d"], label="Baseline", linestyle="--", color="#7f7f7f")
    ax.plot(dates_test, predictions[winner], label=f"Selected: {winner}", color="#c45911")
    ax.set_title(f"Selected model vs baseline ({country})")
    ax.set_ylabel("Next-30-day revenue")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    series_path = os.path.join(FIGURE_DIR, "model_vs_baseline_timeseries.png")
    fig.savefig(series_path, dpi=140)
    plt.close(fig)

    report = {
        "country": country,
        "metrics": metrics,
        "selected_model": winner,
        "figures": [bar_path, series_path],
    }
    with open(os.path.join(BASE_DIR, "reports", "model_comparison.json"), "w") as handle:
        json.dump(report, handle, indent=2, default=str)
    return report


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, default=str))
