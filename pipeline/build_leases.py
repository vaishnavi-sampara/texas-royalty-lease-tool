"""Build the leases table (one row per lease) from the raw RRC lease and well data.

Output: data/processed/leases.parquet, in the format from docs/data_contracts.md.

How each column is filled:
- lease_key: DISTRICT_NAME + "-" + LEASE_NO + "-" + OIL_GAS_CODE (rule 1),
  the same key as load_production and load_well_counts. LEASE_NO keeps any
  leading zeros, as in the raw file.
- lease_name, operator_name, field_name: taken from the lease's most recent
  month in the lease cycle table, so operator_name is the latest operator
  (rule 4: operators change, the lease key does not).
- county: COUNTY_NAME from the well completion table. If a lease's wells are
  in more than one county, the county with the most wells (distinct API
  numbers, so a recompleted well counts once) is used; ties go to the first
  name alphabetically.
- wells: from Rahul's load_well_counts, so the project has one definition of
  "wells" (distinct API numbers).
- Leases with no oil or gas in any month from 2015 on are excluded (rule 3).

Usage from the command line:
    python -m pipeline.build_leases
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.load_well_counts import load_well_counts

DISTRICT = "08"
START_MONTH = "201501"

LEASES_COLUMNS = [
    "lease_key",
    "district",
    "lease_number",
    "oil_gas_code",
    "lease_name",
    "operator_name",
    "field_name",
    "county",
    "wells",
]

DEFAULT_LEASE_CYCLE_PATH = Path("data/raw/OG_LEASE_CYCLE_DATA_TABLE.dsv")
DEFAULT_WELL_PATH = Path("data/raw/OG_WELL_COMPLETION_DATA_TABLE.dsv")
DEFAULT_OUTPUT_PATH = Path("data/processed/leases.parquet")


def _dsv(path: str | Path) -> str:
    """DuckDB expression that reads a raw '}'-delimited RRC file as text."""
    safe = str(path).replace("\\", "/")
    return f"read_csv('{safe}', delim='}}', header=true, all_varchar=true, quote='')"


def leases_sql(lease_cycle_path: str | Path, well_path: str | Path) -> str:
    """SQL for the leases table. Expects a registered table `well_counts`
    (lease_key, wells) and the parameters [district, start_month, district]."""
    return f"""
        WITH cycle AS (
            SELECT
                DISTRICT_NAME || '-' || LEASE_NO || '-' || OIL_GAS_CODE AS lease_key,
                *,
                coalesce(try_cast(LEASE_OIL_PROD_VOL  AS DOUBLE), 0)
                  + coalesce(try_cast(LEASE_COND_PROD_VOL AS DOUBLE), 0)
                  + coalesce(try_cast(LEASE_GAS_PROD_VOL  AS DOUBLE), 0)
                  + coalesce(try_cast(LEASE_CSGD_PROD_VOL AS DOUBLE), 0) AS total_volume
            FROM {_dsv(lease_cycle_path)}
            WHERE trim(DISTRICT_NAME) = ?
              AND CYCLE_YEAR_MONTH >= ?
        ),

        -- Rule 3: keep leases with any production from the start month on
        producing AS (
            SELECT lease_key
            FROM cycle
            GROUP BY lease_key
            HAVING max(total_volume) > 0
        ),

        -- Name, operator and field from each lease's most recent month
        latest AS (
            SELECT
                lease_key,
                arg_max(DISTRICT_NAME,  CYCLE_YEAR_MONTH) AS district,
                arg_max(LEASE_NO,       CYCLE_YEAR_MONTH) AS lease_number,
                arg_max(OIL_GAS_CODE,   CYCLE_YEAR_MONTH) AS oil_gas_code,
                arg_max(LEASE_NAME,     CYCLE_YEAR_MONTH) AS lease_name,
                arg_max(OPERATOR_NAME,  CYCLE_YEAR_MONTH) AS operator_name,
                arg_max(FIELD_NAME,     CYCLE_YEAR_MONTH) AS field_name
            FROM cycle
            GROUP BY lease_key
        ),

        -- County with the most wells on the lease
        county_counts AS (
            SELECT
                DISTRICT_NAME || '-' || LEASE_NO || '-' || OIL_GAS_CODE AS lease_key,
                COUNTY_NAME AS county,
                -- Distinct API numbers, so a recompleted well counts once
                count(DISTINCT API_COUNTY_CODE || API_UNIQUE_NO) AS n
            FROM {_dsv(well_path)}
            WHERE trim(DISTRICT_NAME) = ?
              AND nullif(trim(COUNTY_NAME), '') IS NOT NULL
            GROUP BY 1, 2
        ),
        county AS (
            SELECT lease_key, county
            FROM county_counts
            QUALIFY row_number() OVER (PARTITION BY lease_key ORDER BY n DESC, county) = 1
        )

        SELECT
            latest.lease_key,
            latest.district,
            latest.lease_number,
            latest.oil_gas_code,
            latest.lease_name,
            latest.operator_name,
            latest.field_name,
            county.county,
            coalesce(well_counts.wells, 0) AS wells
        FROM latest
        JOIN producing USING (lease_key)
        LEFT JOIN county USING (lease_key)
        LEFT JOIN well_counts USING (lease_key)
        ORDER BY latest.lease_key
    """


def build_leases(
    lease_cycle_path: str | Path = DEFAULT_LEASE_CYCLE_PATH,
    well_path: str | Path = DEFAULT_WELL_PATH,
    district: str = DISTRICT,
    start_month: str = START_MONTH,
) -> pd.DataFrame:
    """Return the leases table, one row per lease, sorted by lease_key."""
    well_counts = load_well_counts(well_path, district)

    con = duckdb.connect()
    try:
        con.register("well_counts", well_counts)
        df = con.execute(
            leases_sql(lease_cycle_path, well_path),
            [district, start_month, district],
        ).df()
    finally:
        con.close()

    if df.empty:
        raise ValueError(f"No producing District {district} leases from {start_month} found in {lease_cycle_path}")

    df["wells"] = df["wells"].astype("int64")
    return df[LEASES_COLUMNS]


def save_leases(
    lease_cycle_path: str | Path = DEFAULT_LEASE_CYCLE_PATH,
    well_path: str | Path = DEFAULT_WELL_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Build the leases table and write it to Parquet. Returns the DataFrame."""
    df = build_leases(lease_cycle_path, well_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the District 08 leases table.")
    parser.add_argument("--lease-cycle", type=Path, default=DEFAULT_LEASE_CYCLE_PATH)
    parser.add_argument("--wells", type=Path, default=DEFAULT_WELL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    df = save_leases(args.lease_cycle, args.wells, args.output)
    print(f"Saved {len(df)} leases to {args.output}")


if __name__ == "__main__":
    main()
