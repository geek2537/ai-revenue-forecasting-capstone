"""Data ingestion and feature engineering for AAVAIL invoice time series."""

from __future__ import annotations

import os
import re
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd

STANDARD_COLUMNS = [
    "country",
    "customer_id",
    "day",
    "invoice",
    "month",
    "price",
    "stream_id",
    "times_viewed",
    "year",
]

COLUMN_ALIASES = {
    "StreamID": "stream_id",
    "TimesViewed": "times_viewed",
    "total_price": "price",
}


def fetch_data(data_dir: str) -> pd.DataFrame:
    """Load every JSON invoice file in a directory into one cleaned DataFrame."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"specified data dir does not exist: {data_dir}")

    file_list = [
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.endswith(".json")
    ]
    if not file_list:
        raise ValueError(f"specified data dir does not contain JSON files: {data_dir}")

    frames = []
    for path in sorted(file_list):
        try:
            frame = pd.read_json(path)
        except ValueError as exc:
            raise ValueError(f"could not parse JSON invoices from {path}") from exc
        frames.append(_normalize_columns(frame, path))

    df = pd.concat(frames, ignore_index=True, sort=True)
    dates = [
        f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        for year, month, day in zip(df["year"], df["month"], df["day"])
    ]
    df["invoice_date"] = np.array(dates, dtype="datetime64[D]")
    df["invoice"] = [re.sub(r"\D+", "", str(value)) for value in df["invoice"].values]
    df["country"] = df["country"].astype(str).str.strip()
    df.sort_values("invoice_date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _normalize_columns(df: pd.DataFrame, path: str) -> pd.DataFrame:
    renamed = df.rename(columns=COLUMN_ALIASES)
    missing = set(STANDARD_COLUMNS) - set(renamed.columns)
    if missing:
        raise ValueError(f"columns could not be matched in {path}: {sorted(missing)}")
    return renamed[STANDARD_COLUMNS]


def convert_to_ts(df_orig: pd.DataFrame, country: str | None = None) -> pd.DataFrame:
    """Aggregate invoice rows to a complete daily time series."""
    if country:
        if country not in set(df_orig["country"].unique()):
            raise ValueError(f"country not found: {country}")
        df = df_orig.loc[df_orig["country"] == country].copy()
    else:
        df = df_orig.copy()

    if df.empty:
        raise ValueError("no rows available to convert to a time series")

    start = pd.Timestamp(df["invoice_date"].min())
    stop = pd.Timestamp(df["invoice_date"].max())
    days = pd.date_range(start, stop, freq="D")

    grouped = df.groupby("invoice_date").agg(
        purchases=("invoice", "size"),
        unique_invoices=("invoice", "nunique"),
        unique_streams=("stream_id", "nunique"),
        total_views=("times_viewed", "sum"),
        revenue=("price", "sum"),
    )
    grouped.index = pd.to_datetime(grouped.index)
    grouped = grouped.reindex(days, fill_value=0)
    grouped.index.name = "date"
    result = grouped.reset_index()
    result["year_month"] = result["date"].dt.strftime("%Y-%m")
    return result


def country_slug(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().lower())


def fetch_ts(data_dir: str, clean: bool = False) -> dict[str, pd.DataFrame]:
    """
    Ingest JSON invoices and return daily time series for all countries
    plus the top ten countries by revenue. Cached under <data_dir>/ts-data.
    """
    ts_data_dir = os.path.join(data_dir, "ts-data")
    if clean and os.path.isdir(ts_data_dir):
        shutil.rmtree(ts_data_dir)
    os.makedirs(ts_data_dir, exist_ok=True)

    cached = [name for name in os.listdir(ts_data_dir) if name.endswith(".csv")]
    if cached:
        return {
            re.sub(r"^ts-", "", name[:-4]): pd.read_csv(
                os.path.join(ts_data_dir, name), parse_dates=["date"]
            )
            for name in cached
        }

    df = fetch_data(data_dir)
    table = (
        df.pivot_table(index="country", values="price", aggfunc="sum")
        .rename(columns={"price": "total_revenue"})
        .sort_values("total_revenue", ascending=False)
    )
    top_countries = list(table.index[:10])

    series = {"all": convert_to_ts(df)}
    for country in top_countries:
        series[country_slug(country)] = convert_to_ts(df, country=country)

    for key, item in series.items():
        item.to_csv(os.path.join(ts_data_dir, f"ts-{key}.csv"), index=False)
    return series


def engineer_features(df: pd.DataFrame, training: bool = True):
    """
    Build lag features for a 30-day revenue target.

    For each day t the target is revenue from [t, t+30).
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)

    revenue = work["revenue"].to_numpy(dtype=float)
    invoices = work["unique_invoices"].to_numpy(dtype=float)
    views = work["total_views"].to_numpy(dtype=float)
    dates = work["date"].to_numpy(dtype="datetime64[D]")
    n = len(work)

    rev_c = np.cumsum(np.insert(revenue, 0, 0.0))
    inv_c = np.cumsum(np.insert(invoices, 0, 0.0))
    view_c = np.cumsum(np.insert(views, 0, 0.0))

    def trailing_sum(prefix, width, index):
        start = max(0, index - width)
        return prefix[index] - prefix[start]

    def forward_sum(prefix, width, index):
        stop = min(n, index + width)
        return prefix[stop] - prefix[index]

    windows = (7, 14, 28, 70)
    features = defaultdict(list)
    y = np.zeros(n)

    for i in range(n):
        for width in windows:
            features[f"previous_{width}"].append(trailing_sum(rev_c, width, i))
        y[i] = forward_sum(rev_c, 30, i)

        year_index = i - 365
        if year_index >= 0:
            features["previous_year"].append(forward_sum(rev_c, 30, year_index))
        else:
            features["previous_year"].append(0.0)

        features["recent_invoices"].append(trailing_sum(inv_c, 30, i) / 30.0)
        features["recent_views"].append(trailing_sum(view_c, 30, i) / 30.0)

    X = pd.DataFrame(features).fillna(0)
    mask = X.sum(axis=1) > 0
    X = X.loc[mask].reset_index(drop=True)
    y = y[mask.to_numpy()]
    dates = dates[mask.to_numpy()]

    if training and len(X) > 30:
        X = X.iloc[:-30].reset_index(drop=True)
        y = y[:-30]
        dates = dates[:-30]

    return X, y, dates
