"""
Read OG_WELL_COMPLETION_DATA_TABLE.dsv and produce a well-count-per-lease table.

Output schema: lease_key (str), wells (int)
  - lease_key matches the production and leases tables: "08-12345-O"
  - wells = count of distinct API numbers (API_COUNTY_CODE + API_UNIQUE_NO) on
    the lease, per docs/data_contracts.md. A recompleted well can get a new
    WELL_NO (e.g. "1" and "1 C") but keeps its API number, so it counts once.

The district filter uses DISTRICT_NAME (the official RRC district, e.g. "08"),
which is also the district in lease_key. In the dump DISTRICT_NAME '08'
corresponds to DISTRICT_NO code '10'.
"""
from pathlib import Path

import duckdb
import pandas as pd


def _dsv(path: str | Path) -> str:
    safe = str(path).replace("\\", "/")
    return f"read_csv('{safe}', delim='}}', header=true, all_varchar=true, quote='')"


def load_well_counts(dsv_path: str | Path, district: str = "08") -> pd.DataFrame:
    """Return a DataFrame with columns lease_key (str) and wells (int).

    Reads from OG_WELL_COMPLETION_DATA_TABLE.dsv (or the sample equivalent).
    `district` is the RRC district name (DISTRICT_NAME), e.g. "08".
    """
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT
                DISTRICT_NAME || '-' || LEASE_NO || '-' || OIL_GAS_CODE AS lease_key,
                COUNT(DISTINCT API_COUNTY_CODE || API_UNIQUE_NO)::INTEGER AS wells
            FROM {_dsv(dsv_path)}
            WHERE DISTRICT_NAME = ?
            GROUP BY DISTRICT_NAME, LEASE_NO, OIL_GAS_CODE
            ORDER BY lease_key
            """,
            [district],
        ).df()
    finally:
        con.close()
    return df


def save_well_counts(
    dsv_path: str | Path,
    out_path: str | Path = "data/processed/well_counts.parquet",
    district: str = "08",
) -> pd.DataFrame:
    """Load well counts and write to Parquet. Returns the DataFrame."""
    df = load_well_counts(dsv_path, district)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
