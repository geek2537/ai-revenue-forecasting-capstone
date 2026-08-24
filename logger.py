"""Train and predict logging with isolated test vs production files."""

from __future__ import annotations

import csv
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_log_dir() -> str:
    return os.environ.get("AAVAIL_LOG_DIR", os.path.join(BASE_DIR, "logs"))


LOG_DIR = get_log_dir()

TRAIN_HEADER = [
    "timestamp",
    "country",
    "date_start",
    "date_end",
    "metric",
    "runtime",
    "model_version",
    "model_version_note",
    "test",
]
PREDICT_HEADER = [
    "timestamp",
    "country",
    "y_pred",
    "y_proba",
    "target_date",
    "runtime",
    "model_version",
    "test",
]


def ensure_log_dir(path: str | None = None) -> str:
    directory = path or get_log_dir()
    os.makedirs(directory, exist_ok=True)
    return directory


def _log_path(kind: str, test: bool = False, log_dir: str | None = None) -> str:
    directory = ensure_log_dir(log_dir)
    suffix = "test" if test else "prod"
    return os.path.join(directory, f"{kind}-{suffix}.log")


def _append_row(path: str, header: list[str], row: dict) -> None:
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def update_train_log(
    country,
    date_range,
    metric,
    runtime,
    model_version,
    model_version_note,
    test=False,
    log_dir=None,
):
    start, end = date_range
    _append_row(
        _log_path("train", test=test, log_dir=log_dir),
        TRAIN_HEADER,
        {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
            "country": country,
            "date_start": start,
            "date_end": end,
            "metric": metric,
            "runtime": runtime,
            "model_version": model_version,
            "model_version_note": model_version_note,
            "test": test,
        },
    )


def update_predict_log(
    country,
    y_pred,
    y_proba,
    target_date,
    runtime,
    model_version,
    test=False,
    log_dir=None,
):
    _append_row(
        _log_path("predict", test=test, log_dir=log_dir),
        PREDICT_HEADER,
        {
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
            "country": country,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "target_date": target_date,
            "runtime": runtime,
            "model_version": model_version,
            "test": test,
        },
    )


def read_log(kind: str, test: bool = False, log_dir: str | None = None) -> list[dict]:
    path = _log_path(kind, test=test, log_dir=log_dir)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))
