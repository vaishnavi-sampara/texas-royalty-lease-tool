"""Shared helpers for reading the raw RRC files (Production Data Query dump).

The files are '}'-delimited. Every column is read as text to keep leading zeros,
and quotes are read as plain characters because some lease names contain them.

The district rule, used by every module that reads a raw lease or well file:
- the district is DISTRICT_NAME, the official RRC district (e.g. "08")
- where DISTRICT_NAME is blank, it is looked up from DISTRICT_NO in the RRC
  district table

DISTRICT_NO is an internal code, not the district: District 08 is code '10', and
code '08' is District 7B.

The district table is kept in data/reference/, as a copy of
GP_DISTRICT_DATA_TABLE.dsv from the dump.
"""

from pathlib import Path

DISTRICT = "08"
START_MONTH = 201501

REPO = Path(__file__).resolve().parents[1]
DISTRICT_TABLE_PATH = REPO / "data" / "reference" / "GP_DISTRICT_DATA_TABLE.dsv"


def dsv_sql(path: str | Path) -> str:
    """DuckDB expression that reads a raw RRC file, all columns as text."""
    safe = Path(path).as_posix().replace("'", "''")
    return f"read_csv('{safe}', delim='}}', header=true, all_varchar=true, quote='', escape='')"


def dsv_with_district_sql(path: str | Path) -> str:
    """Like dsv_sql, but with the district rule applied to DISTRICT_NAME.

    The file needs DISTRICT_NAME and DISTRICT_NO columns. A blank name with a
    DISTRICT_NO that isn't in the district table becomes NULL.
    """
    return f"""(
        SELECT raw.* REPLACE (
            coalesce(nullif(trim(raw.DISTRICT_NAME), ''), lookup.name) AS DISTRICT_NAME
        )
        FROM {dsv_sql(path)} AS raw
        LEFT JOIN (
            SELECT trim(DISTRICT_NO) AS code, trim(DISTRICT_NAME) AS name
            FROM {dsv_sql(DISTRICT_TABLE_PATH)}
        ) AS lookup ON trim(raw.DISTRICT_NO) = lookup.code
    )"""
