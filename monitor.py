"""Monitor forecast performance against realized 30-day revenue."""

from __future__ import annotations

import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cslib import engineer_features, fetch_ts
from logger import read_log
from model import DATA_DIR, MODEL_DIR, model_load, model_predict, normalize_country

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")


def summarize_performance(country: str = "all", test: bool = False, data_dir: str | None = None):
    country = normalize_country(country)
    prefix = "test" if test else "sl"
    all_data, all_models = model_load(prefix=prefix, data_dir=data_dir or DATA_DIR, training=False)
    data = all_data[country]
    preds = all_models[country].predict(data["X"])
    y_true = np.asarray(data["y"], dtype=float)
    rmse = float(np.sqrt(np.mean((preds - y_true) ** 2)))
    mape = float(np.mean(np.abs((preds - y_true) / np.clip(y_true, 1e-6, None))) * 100)
    recent = []
    for row in read_log("predict", test=test)[-20:]:
        if row.get("country") in {country, "all"} or country == "all":
            recent.append(row)
    return {
        "country": country,
        "n_points": int(len(y_true)),
        "rmse": rmse,
        "mape": mape,
        "mean_predicted": float(np.mean(preds)),
        "mean_actual": float(np.mean(y_true)),
        "recent_logged_predictions": recent,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds"),
    }


def plot_performance(country: str = "all", test: bool = False, data_dir: str | None = None) -> str:
    country = normalize_country(country)
    prefix = "test" if test else "sl"
    all_data, all_models = model_load(prefix=prefix, data_dir=data_dir or DATA_DIR, training=False)
    data = all_data[country]
    preds = all_models[country].predict(data["X"])
    dates = pd.to_datetime(data["dates"])

    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, f"monitor_{country}.png")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, data["y"], label="Actual 30-day revenue", color="#1f4e79")
    ax.plot(dates, preds, label="Model forecast", color="#c45911", alpha=0.85)
    ax.set_title(f"Performance monitor: {country.replace('_', ' ').title()}")
    ax.set_xlabel("Forecast origin date")
    ax.set_ylabel("Next-30-day revenue")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def simulate_daily_queries(country: str = "all", n_days: int = 21, test: bool = False) -> pd.DataFrame:
    """Walk forward over recent dates to populate monitoring logs."""
    country = normalize_country(country)
    prefix = "test" if test else "sl"
    all_data, all_models = model_load(prefix=prefix, training=False)
    dates = all_data[country]["dates"][-n_days:]
    rows = []
    for value in dates:
        year, month, day = str(value).split("-")
        result = model_predict(
            country,
            year,
            month,
            day,
            all_models=all_models,
            all_data=all_data,
            test=test,
        )
        rows.append(result)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(summarize_performance(country="all"))
    print("wrote", plot_performance(country="all"))
