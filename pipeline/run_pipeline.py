"""One-command pipeline run.

Runs the pipeline steps in order and writes the processed tables to one folder:
1. production loader: data/processed/production.parquet, with is_complete set
   from the latest-complete-month cut-off (no hard-coded month)
2. price loader: data/processed/prices.csv
3. data vintage: data/processed/vintage.json (RRC download date, latest
   complete month, run date)

Usage from the command line (defaults are the paths in data/raw/):
    python -m pipeline.run_pipeline --rrc-download-date 2026-11-10
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from pipeline import load_prices, load_production

DEFAULT_OUTPUT_DIR = Path("data/processed")
VINTAGE_FILE = "vintage.json"


def run_pipeline(
    lease_cycle_path: Path = load_production.DEFAULT_INPUT_PATH,
    wti_path: Path = load_prices.DEFAULT_WTI_PATH,
    henry_hub_path: Path = load_prices.DEFAULT_HENRY_HUB_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    rrc_download_date: dt.date | None = None,
    run_date: dt.date | None = None,
) -> dict:
    """Run every step, write the processed tables to output_dir, and return the vintage."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Production: loading the lease cycle table and applying the cut-off...")
    production = load_production.save_production(lease_cycle_path, output_dir / "production.parquet")
    latest = production.loc[production["is_complete"], "year_month"].max()
    print(
        f"    {len(production):,} rows for {production['lease_key'].nunique():,} leases, "
        f"complete through {latest:%Y-%m}"
    )

    print("2/3 Prices: loading EIA WTI and Henry Hub...")
    prices = load_prices.save_prices(wti_path, henry_hub_path, output_dir / "prices.csv")
    print(f"    {len(prices):,} months ({prices['year_month'].min()} to {prices['year_month'].max()})")

    print("3/3 Vintage: saving the data vintage...")
    vintage = {
        "rrc_download_date": rrc_download_date.isoformat() if rrc_download_date else None,
        "latest_complete_month": f"{pd.Timestamp(latest):%Y-%m}",
        "run_date": (run_date or dt.date.today()).isoformat(),
    }
    (output_dir / VINTAGE_FILE).write_text(json.dumps(vintage, indent=2) + "\n")
    print(f"    {vintage}")
    print(f"Done. Processed tables are in {output_dir}")
    return vintage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the whole data pipeline.")
    parser.add_argument("--lease-cycle", type=Path, default=load_production.DEFAULT_INPUT_PATH)
    parser.add_argument("--wti", type=Path, default=load_prices.DEFAULT_WTI_PATH)
    parser.add_argument("--henry-hub", type=Path, default=load_prices.DEFAULT_HENRY_HUB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rrc-download-date", type=dt.date.fromisoformat, default=None,
        help="date the RRC dump was downloaded, YYYY-MM-DD",
    )
    args = parser.parse_args(argv)
    run_pipeline(
        args.lease_cycle, args.wti, args.henry_hub, args.output_dir, args.rrc_download_date
    )


if __name__ == "__main__":
    main()
