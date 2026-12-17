"""Build the District 08 production table from OG_LEASE_CYCLE_DATA_TABLE.dsv.

The raw file is about 13 GB and '}'-delimited. DuckDB reads it in one query.
Output: data/processed/production.parquet, in the format from docs/data_contracts.md.

The district follows the shared rule in pipeline/rrc_files.py: DISTRICT_NAME, or
looked up from DISTRICT_NO where the name is blank.

is_complete comes from the latest-complete-month cut-off
(pipeline/latest_complete_month.py), run on the loaded table, unless a month
is passed in.

Usage from the command line:
    python -m pipeline.load_production
"""

import argparse
import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.latest_complete_month import cut_off_month
from pipeline.rrc_files import DISTRICT, START_MONTH, dsv_with_district_sql

DATA_CONTRACT_COLUMNS = [
    "lease_key",
    "district",
    "oil_gas_code",
    "year_month",
    "oil_bbl",
    "gas_mcf",
    "is_complete",
]

DEFAULT_INPUT_PATH = Path("data/raw/OG_LEASE_CYCLE_DATA_TABLE.dsv")
DEFAULT_OUTPUT_PATH = Path("data/processed/production.parquet")


# District 08 rows in the data contract format, without is_complete, which is set
# in load_production once the cut-off is known.
PRODUCTION_SQL = """
WITH district_rows AS (
    SELECT
        $district || '-' || LEASE_NO || '-' || OIL_GAS_CODE AS lease_key,
        $district AS district,
        OIL_GAS_CODE AS oil_gas_code,
        strptime(CYCLE_YEAR_MONTH, '%Y%m')::TIMESTAMP AS year_month,
        CAST(LEASE_OIL_PROD_VOL AS DOUBLE) + CAST(LEASE_COND_PROD_VOL AS DOUBLE) AS oil_bbl,
        CAST(LEASE_GAS_PROD_VOL AS DOUBLE) + CAST(LEASE_CSGD_PROD_VOL AS DOUBLE) AS gas_mcf
    FROM {lease_cycle}
    WHERE DISTRICT_NAME = $district
      AND CAST(CYCLE_YEAR_MONTH AS INTEGER) >= $start_month
)
SELECT *
FROM district_rows
-- Rule 3: drop leases with no oil or gas in any month
WHERE lease_key IN (SELECT lease_key FROM district_rows WHERE oil_bbl > 0 OR gas_mcf > 0)
ORDER BY lease_key, year_month
"""


def load_production(
    dsv_path: Path,
    start_month: int = START_MONTH,
    latest_complete_month: str | dt.date | None = None,
) -> pd.DataFrame:
    """Return the District 08 production table, sorted by lease_key and year_month.

    is_complete is True up to the latest complete month. If latest_complete_month
    isn't given (as "YYYY-MM" or a date), it is found with the cut-off.
    """
    con = duckdb.connect()
    try:
        df = con.execute(PRODUCTION_SQL.format(lease_cycle=dsv_with_district_sql(dsv_path)), {
            "district": DISTRICT,
            "start_month": start_month,
        }).df()
    finally:
        con.close()

    if df.empty:
        raise ValueError(f"No District {DISTRICT} rows from {start_month} found in {dsv_path}")

    # Same column types as the data contract
    for col in ["lease_key", "district", "oil_gas_code"]:
        df[col] = df[col].astype("str")
    df["year_month"] = df["year_month"].astype("datetime64[us]")

    if latest_complete_month is None:
        latest_complete_month = cut_off_month(df)
    df["is_complete"] = df["year_month"] <= pd.Timestamp(latest_complete_month)
    return df[DATA_CONTRACT_COLUMNS]


def save_production(
    dsv_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    latest_complete_month: str | dt.date | None = None,
) -> pd.DataFrame:
    """Build the production table and write it to Parquet. Returns the DataFrame."""
    df = load_production(dsv_path, latest_complete_month=latest_complete_month)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the District 08 production table.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--latest-complete", default=None, help="YYYY-MM (default: found with the cut-off)"
    )
    args = parser.parse_args()

    df = save_production(args.input, args.output, args.latest_complete)
    print(f"Saved {len(df)} rows for {df['lease_key'].nunique()} leases to {args.output}")


if __name__ == "__main__":
    main()
