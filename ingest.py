#!/usr/bin/env python
"""Automate AAVAIL invoice ingestion into daily country time series."""

from __future__ import annotations

import argparse
import os

from cslib import fetch_data, fetch_ts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ingest(data_dir: str, clean: bool = False) -> dict:
    raw = fetch_data(data_dir)
    series = fetch_ts(data_dir, clean=clean)
    return {
        "source": data_dir,
        "raw_rows": int(len(raw)),
        "series": {name: int(len(frame)) for name, frame in series.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest AAVAIL invoice JSON files")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(BASE_DIR, "cs-train"),
        help="Directory containing monthly invoice JSON files",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Rebuild cached daily time-series files",
    )
    args = parser.parse_args()
    summary = ingest(args.data_dir, clean=args.clean)
    print(f"ingested {summary['raw_rows']} invoice rows from {summary['source']}")
    for name, rows in sorted(summary["series"].items()):
        print(f"  {name}: {rows} daily rows")


if __name__ == "__main__":
    main()
