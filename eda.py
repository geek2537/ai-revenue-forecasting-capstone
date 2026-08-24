#!/usr/bin/env python
"""Exploratory analysis and stakeholder visualizations for AAVAIL revenue."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cslib import fetch_data, fetch_ts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(BASE_DIR, "reports", "figures")
DATA_DIR = os.path.join(BASE_DIR, "cs-train")


def run_eda(data_dir: str = DATA_DIR) -> dict:
    os.makedirs(FIGURE_DIR, exist_ok=True)
    raw = fetch_data(data_dir)
    series = fetch_ts(data_dir)

    country_revenue = (
        raw.groupby("country")["price"].sum().sort_values(ascending=False).head(10)
    )
    monthly = series["all"].copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.to_period("M").astype(str)
    monthly_rev = monthly.groupby("month")["revenue"].sum()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].barh(country_revenue.index[::-1], country_revenue.values[::-1], color="#1f4e79")
    axes[0, 0].set_title("Top 10 countries by invoice revenue")
    axes[0, 0].set_xlabel("Revenue")

    axes[0, 1].plot(pd.to_datetime(series["all"]["date"]), series["all"]["revenue"], color="#2e75b6")
    axes[0, 1].set_title("Daily revenue, all countries")
    axes[0, 1].set_ylabel("Revenue")

    axes[1, 0].bar(monthly_rev.index, monthly_rev.values, color="#548235")
    axes[1, 0].set_title("Monthly revenue, all countries")
    axes[1, 0].tick_params(axis="x", rotation=60)
    axes[1, 0].set_ylabel("Revenue")

    if "united_kingdom" in series:
        uk = series["united_kingdom"]
        rest = series["all"]["revenue"] - uk["revenue"]
        axes[1, 1].plot(pd.to_datetime(uk["date"]), uk["revenue"], label="United Kingdom")
        axes[1, 1].plot(pd.to_datetime(series["all"]["date"]), rest, label="All other countries")
        axes[1, 1].set_title("UK vs rest-of-world daily revenue")
        axes[1, 1].legend()
    else:
        axes[1, 1].hist(series["all"]["revenue"], bins=30, color="#c45911")
        axes[1, 1].set_title("Daily revenue distribution")

    fig.suptitle("AAVAIL revenue EDA", fontsize=14)
    fig.tight_layout()
    overview = os.path.join(FIGURE_DIR, "eda_overview.png")
    fig.savefig(overview, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    missing = raw.isna().mean().sort_values(ascending=False)
    ax.bar(missing.index, missing.values, color="#833c0c")
    ax.set_title("Share of missing values after ingestion")
    ax.set_ylabel("Fraction missing")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    missing_path = os.path.join(FIGURE_DIR, "eda_missingness.png")
    fig.savefig(missing_path, dpi=140)
    plt.close(fig)

    return {
        "rows": int(len(raw)),
        "countries": int(raw["country"].nunique()),
        "date_min": str(raw["invoice_date"].min().date()),
        "date_max": str(raw["invoice_date"].max().date()),
        "figures": [overview, missing_path],
        "top_country": str(country_revenue.index[0]),
        "top_country_share": float(country_revenue.iloc[0] / raw["price"].sum()),
    }


if __name__ == "__main__":
    summary = run_eda()
    print(summary)
