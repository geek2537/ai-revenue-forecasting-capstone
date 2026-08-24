"""Train, load, and score 30-day AAVAIL revenue models by country."""

from __future__ import annotations

import os
import re
import time

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cslib import country_slug, engineer_features, fetch_ts
from logger import update_predict_log, update_train_log

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_VERSION = "1.0"
MODEL_VERSION_NOTE = "ridge 30-day revenue forecast (selected over RF/GBM/baseline)"


def get_model_dir() -> str:
    return os.environ.get("AAVAIL_MODEL_DIR", os.path.join(BASE_DIR, "models"))


def get_data_dir() -> str:
    return os.environ.get("AAVAIL_DATA_DIR", os.path.join(BASE_DIR, "cs-train"))


MODEL_DIR = get_model_dir()
DATA_DIR = get_data_dir()


def _model_filename(tag: str, test: bool = False) -> str:
    prefix = "test" if test else "sl"
    safe_tag = country_slug(tag)
    return os.path.join(get_model_dir(), f"{prefix}-{safe_tag}-{MODEL_VERSION.replace('.', '_')}.joblib")


def _pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=3.0)),
        ]
    )


def _train_one(df, tag: str, test: bool = False) -> dict:
    started = time.time()
    X, y, dates = engineer_features(df, training=True)
    if test:
        keep = min(len(X), 80)
        X = X.iloc[-keep:]
        y = y[-keep:]
        dates = dates[-keep:]

    if len(X) < 10:
        raise ValueError(f"not enough rows to train a model for {tag}")

    split = TimeSeriesSplit(n_splits=3)
    train_idx, test_idx = list(split.split(X))[-1]
    X_train, X_eval = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_eval = y[train_idx], y[test_idx]

    model = _pipeline()
    model.fit(X_train, y_train)
    eval_rmse = float(np.sqrt(mean_squared_error(y_eval, model.predict(X_eval))))

    model.fit(X, y)
    os.makedirs(get_model_dir(), exist_ok=True)
    path = _model_filename(tag, test=test)
    joblib.dump(model, path)

    elapsed = time.time() - started
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)
    runtime = f"{int(hours):03d}:{int(minutes):02d}:{int(seconds):02d}"
    update_train_log(
        tag,
        (str(dates[0]), str(dates[-1])),
        {"rmse": round(eval_rmse, 2)},
        runtime,
        MODEL_VERSION,
        MODEL_VERSION_NOTE,
        test=test,
    )
    return {"country": tag, "rmse": eval_rmse, "path": path}


def model_train(data_dir: str | None = None, test: bool = False) -> list[dict]:
    """Train one model per time series found in data_dir."""
    data_dir = data_dir or get_data_dir()
    os.makedirs(get_model_dir(), exist_ok=True)
    ts_data = fetch_ts(data_dir)
    results = []
    for country, frame in ts_data.items():
        if test and country not in {"all", "united_kingdom"}:
            continue
        results.append(_train_one(frame, country, test=test))
    return results


def model_load(prefix: str = "sl", data_dir: str | None = None, training: bool = False):
    data_dir = data_dir or get_data_dir()
    model_dir = get_model_dir()
    os.makedirs(model_dir, exist_ok=True)
    models = {}
    for name in os.listdir(model_dir):
        if not name.endswith(".joblib") or not name.startswith(prefix):
            continue
        tag = name.split("-")[1]
        models[tag] = joblib.load(os.path.join(model_dir, name))

    if not models:
        raise FileNotFoundError(
            f"Models with prefix '{prefix}' cannot be found in {model_dir}. Train first."
        )

    ts_data = fetch_ts(data_dir)
    all_data = {}
    for country, frame in ts_data.items():
        X, y, dates = engineer_features(frame, training=training)
        all_data[country] = {
            "X": X,
            "y": y,
            "dates": np.array([str(np.datetime64(d, "D")) for d in dates]),
        }
    return all_data, models


def normalize_country(country: str) -> str:
    if country is None:
        raise ValueError("country is required")
    value = country_slug(str(country))
    if value in {"all", "combined", "total", "worldwide"}:
        return "all"
    return value


def model_predict(country, year, month, day, all_models=None, all_data=None, test=False):
    started = time.time()
    country = normalize_country(country)
    prefix = "test" if test else "sl"
    if all_models is None or all_data is None:
        all_data, all_models = model_load(prefix=prefix, training=False)

    if country not in all_models:
        raise ValueError(f"model for country '{country}' could not be found")

    for part in (year, month, day):
        if re.search(r"\D", str(part)):
            raise ValueError("invalid year, month or day")

    target_date = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    data = all_data[country]
    if target_date not in data["dates"]:
        raise ValueError(
            f"date {target_date} not in range {data['dates'][0]}-{data['dates'][-1]}"
        )

    date_index = int(np.where(data["dates"] == target_date)[0][0])
    query = data["X"].iloc[[date_index]]
    y_pred = all_models[country].predict(query)

    elapsed = time.time() - started
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)
    runtime = f"{int(hours):03d}:{int(minutes):02d}:{int(seconds):02d}"
    update_predict_log(
        country,
        float(y_pred[0]),
        None,
        target_date,
        runtime,
        MODEL_VERSION,
        test=test,
    )
    return {
        "country": country,
        "target_date": target_date,
        "y_pred": [float(y_pred[0])],
        "y_true": float(data["y"][date_index]),
    }
