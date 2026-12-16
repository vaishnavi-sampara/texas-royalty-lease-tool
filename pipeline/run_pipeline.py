"""One-command pipeline run.

Runs the pipeline steps in order and writes the processed tables to one folder:
1. production loader: production.parquet, with is_complete set from the
   latest-complete-month cut-off (no hard-coded month)
2. leases table builder: leases.parquet
3. price loader: prices.csv
4. data vintage: vintage.json (RRC download date, RRC extract dates, latest
   complete month, run date)
5. data-quality checks on the tables just written; the run fails with the list
   of problems if any check fails

The RRC extract date is read from GP_DATE_RANGE_CYCLE_DATA_TABLE.dsv in the dump.
The download date is not in the dump, so it is passed in (null if not given).

Usage from the command line (defaults are the paths in data/raw/):
    python -m pipeline.run_pipeline --rrc-download-date 2026-11-10
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import duckdb
import pandas as pd

from pipeline import build_leases, load_prices, load_production
from pipeline.data_quality_checks import DataQualityError, run_all_checks

DEFAULT_DATE_RANGE_PATH = Path("data/raw/GP_DATE_RANGE_CYCLE_DATA_TABLE.dsv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
VINTAGE_FILE = "vintage.json"


def read_extract_dates(date_range_path: str | Path) -> dict:
    """Read the oil and gas extract dates (e.g. '20-OCT-26') from the RRC date range table."""
    safe = str(date_range_path).replace("\\", "/")
    con = duckdb.connect()
    try:
        rows = con.execute(
            f"SELECT OIL_EXTRACT_DATE, GAS_EXTRACT_DATE "
            f"FROM read_csv('{safe}', delim='}}', header=true, all_varchar=true, quote='')"
        ).fetchall()
    finally:
        con.close()
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {date_range_path}, found {len(rows)}")
    oil, gas = (dt.datetime.strptime(d.strip(), "%d-%b-%y").date() for d in rows[0])
    return {"oil": oil, "gas": gas}


def run_pipeline(
    lease_cycle_path: Path = load_production.DEFAULT_INPUT_PATH,
    well_path: Path = build_leases.DEFAULT_WELL_PATH,
    date_range_path: Path = DEFAULT_DATE_RANGE_PATH,
    wti_path: Path = load_prices.DEFAULT_WTI_PATH,
    henry_hub_path: Path = load_prices.DEFAULT_HENRY_HUB_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    rrc_download_date: dt.date | None = None,
    run_date: dt.date | None = None,
) -> dict:
    """Run every step, write the processed tables to output_dir, and return the vintage.

    Raises DataQualityError if the written tables fail the data-quality checks.
    """
    run_date = run_date or dt.date.today()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Production: loading the lease cycle table and applying the cut-off...")
    production = load_production.save_production(lease_cycle_path, output_dir / "production.parquet")
    latest = production.loc[production["is_complete"], "year_month"].max()
    print(
        f"    {len(production):,} rows for {production['lease_key'].nunique():,} leases, "
        f"complete through {latest:%Y-%m}"
    )

    print("2/5 Leases: building the leases table...")
    leases = build_leases.save_leases(lease_cycle_path, well_path, output_dir / "leases.parquet")
    print(f"    {len(leases):,} leases")

    print("3/5 Prices: loading EIA WTI and Henry Hub...")
    prices = load_prices.save_prices(wti_path, henry_hub_path, output_dir / "prices.csv")
    print(f"    {len(prices):,} months ({prices['year_month'].min()} to {prices['year_month'].max()})")

    print("4/5 Vintage: saving the data vintage...")
    extract = read_extract_dates(date_range_path)
    vintage = {
        "rrc_download_date": rrc_download_date.isoformat() if rrc_download_date else None,
        "rrc_oil_extract_date": extract["oil"].isoformat(),
        "rrc_gas_extract_date": extract["gas"].isoformat(),
        "latest_complete_month": f"{pd.Timestamp(latest):%Y-%m}",
        "run_date": run_date.isoformat(),
    }
    (output_dir / VINTAGE_FILE).write_text(json.dumps(vintage, indent=2) + "\n")
    print(f"    {vintage}")

    print("5/5 Checks: running the data-quality checks...")
    run_all_checks(
        pd.read_parquet(output_dir / "production.parquet"),
        pd.read_parquet(output_dir / "leases.parquet"),
        pd.read_csv(output_dir / "prices.csv", parse_dates=["year_month"]),
        today=run_date,
    )
    print("    all passed")
    print(f"Done. Processed tables are in {output_dir}")
    return vintage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the whole data pipeline.")
    parser.add_argument("--lease-cycle", type=Path, default=load_production.DEFAULT_INPUT_PATH)
    parser.add_argument("--wells", type=Path, default=build_leases.DEFAULT_WELL_PATH)
    parser.add_argument("--date-range", type=Path, default=DEFAULT_DATE_RANGE_PATH)
    parser.add_argument("--wti", type=Path, default=load_prices.DEFAULT_WTI_PATH)
    parser.add_argument("--henry-hub", type=Path, default=load_prices.DEFAULT_HENRY_HUB_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--rrc-download-date", type=dt.date.fromisoformat, default=None,
        help="date the RRC dump was downloaded, YYYY-MM-DD",
    )
    args = parser.parse_args(argv)
    try:
        run_pipeline(
            args.lease_cycle, args.wells, args.date_range, args.wti, args.henry_hub,
            args.output_dir, args.rrc_download_date,
        )
    except DataQualityError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
