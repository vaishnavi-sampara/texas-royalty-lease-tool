"""Search the leases table by lease number, lease name or operator.

Matching is partial and case-insensitive, so "pioneer" finds every lease
operated by PIONEER NATURAL RES. USA, INC. Lease names repeat (there are three
WEST RANCH leases in the sample), so results include the lease key, number and
name as well as the district, county and operator.

Reads the sample leases table by default (format in docs/data_contracts.md).
"""

from pathlib import Path

import pandas as pd

SEARCH_COLUMNS = ["lease_number", "lease_name", "operator_name"]
RESULT_COLUMNS = [
    "lease_key",
    "lease_number",
    "lease_name",
    "operator_name",
    "district",
    "county",
]

DEFAULT_LEASES_PATH = Path("data/sample/leases.parquet")


def load_leases(path: Path = DEFAULT_LEASES_PATH) -> pd.DataFrame:
    """Read the leases table."""
    return pd.read_parquet(path)


def search_leases(leases: pd.DataFrame, query: str) -> pd.DataFrame:
    """Return leases whose lease number, lease name or operator contains query, ignoring case.

    Results are sorted by lease name and lease number. An empty query returns no rows.
    """
    query = query.strip().lower()
    if not query:
        return leases.loc[[], RESULT_COLUMNS].reset_index(drop=True)

    # regex=False because names contain characters like '.', '(' and '&'
    found = pd.Series(False, index=leases.index)
    for col in SEARCH_COLUMNS:
        found |= leases[col].str.lower().str.contains(query, regex=False)

    df = leases.loc[found, RESULT_COLUMNS]
    return df.sort_values(["lease_name", "lease_number"]).reset_index(drop=True)
