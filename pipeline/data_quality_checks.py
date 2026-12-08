"""Automated data-quality checks on the processed tables.

Each check compares a table with docs/data_contracts.md and returns a list of
problems (an empty list means the check passed). run_all_checks runs them all
and raises DataQualityError with every problem it found, so a broken table
fails with a clear message instead of flowing into forecasting.

Checks:
- required columns and types (production, leases, prices)
- no duplicate lease-months in production (and one row per lease in leases)
- no negative oil_bbl or gas_mcf
- valid months: present, the first day of a month, not in the future
- valid district: District 08, with lease_key and oil_gas_code matching it
- every production lease is in leases
- is_complete matches the latest-complete-month cut-off

Usage from the command line (exits with an error if any check fails):
    python -m pipeline.data_quality_checks
    python -m pipeline.data_quality_checks --production data/sample/production.parquet \\
        --leases data/sample/leases.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.latest_complete_month import latest_complete_month

# Column types from docs/data_contracts.md.
CONTRACT_COLUMNS = {
    "production": {
        "lease_key": "string",
        "district": "string",
        "oil_gas_code": "string",
        "year_month": "date",
        "oil_bbl": "float",
        "gas_mcf": "float",
        "is_complete": "bool",
    },
    "leases": {
        "lease_key": "string",
        "district": "string",
        "lease_number": "string",
        "oil_gas_code": "string",
        "lease_name": "string",
        "operator_name": "string",
        "field_name": "string",
        "county": "string",
        "wells": "int",
    },
    "prices": {
        "year_month": "date",
        "wti_usd_bbl": "float",
        "henry_hub_usd_mmbtu": "float",
    },
}

# The project covers RRC District 08 (data/sample/sample_info.json: "district": "08").
DISTRICTS = ("08",)
OIL_GAS_CODES = ("O", "G")
LEASE_KEY = re.compile(r"^[0-9A-Z]{2}-\d+-[OG]$")
MAX_EXAMPLES = 3

DEFAULT_PRODUCTION = Path("data/processed/production.parquet")
DEFAULT_LEASES = Path("data/processed/leases.parquet")
DEFAULT_PRICES = Path("data/processed/prices.csv")


class DataQualityError(ValueError):
    """Raised when a processed table breaks the data contracts."""


def _examples(values) -> str:
    """A few example values for an error message."""
    values = [str(v) for v in values]
    shown = ", ".join(values[:MAX_EXAMPLES])
    return shown + (", ..." if len(values) > MAX_EXAMPLES else "")


def _rows(df: pd.DataFrame, mask: pd.Series) -> str:
    """Example rows (lease_key and year_month where present) for an error message."""
    cols = [c for c in ("lease_key", "year_month") if c in df.columns]
    bad = df.loc[mask, cols].head(MAX_EXAMPLES + 1)
    return _examples(" ".join(_show(v) for v in row) for row in bad.itertuples(index=False))


def _show(value) -> str:
    """Months as YYYY-MM, everything else as is."""
    return f"{value:%Y-%m}" if isinstance(value, dt.date) and not pd.isna(value) else str(value)


# ---------------------------------------------------------------------------
# 1. Required columns and types
# ---------------------------------------------------------------------------

def _has_type(series: pd.Series, kind: str) -> bool:
    if kind == "string":
        if pd.api.types.is_string_dtype(series):
            return True
        return series.dtype == object and series.dropna().map(type).eq(str).all()
    if kind == "float":
        return pd.api.types.is_float_dtype(series)
    if kind == "int":
        return pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if kind == "bool":
        return pd.api.types.is_bool_dtype(series)
    if kind == "date":
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        values = series.dropna()
        return series.dtype == object and values.map(
            lambda v: isinstance(v, dt.date) and not isinstance(v, dt.datetime)
        ).all()
    raise ValueError(f"Unknown type {kind!r}")


def check_columns_and_types(df: pd.DataFrame, table: str) -> list[str]:
    """Every contract column is present with the contract type (extra columns are allowed)."""
    problems = []
    for column, kind in CONTRACT_COLUMNS[table].items():
        if column not in df.columns:
            problems.append(f"{table}: missing required column '{column}'.")
        elif not _has_type(df[column], kind):
            problems.append(f"{table}: column '{column}' should be {kind} but is {df[column].dtype}.")
    return problems


# ---------------------------------------------------------------------------
# 2. No duplicate lease-months
# ---------------------------------------------------------------------------

def check_no_duplicate_lease_months(production: pd.DataFrame) -> list[str]:
    """production has one row per lease per month."""
    dup = production.duplicated(["lease_key", "year_month"], keep=False)
    if not dup.any():
        return []
    n = production.loc[dup, ["lease_key", "year_month"]].drop_duplicates().shape[0]
    return [f"production: {n} lease-months appear more than once (e.g. {_rows(production, dup)})."]


def check_one_row_per_lease(leases: pd.DataFrame) -> list[str]:
    """leases has one row per lease."""
    dup = leases.duplicated("lease_key", keep=False)
    if not dup.any():
        return []
    keys = leases.loc[dup, "lease_key"].unique()
    return [f"leases: {len(keys)} lease_keys appear more than once (e.g. {_examples(keys)})."]


# ---------------------------------------------------------------------------
# 3. No negative volumes
# ---------------------------------------------------------------------------

def check_no_negative_volumes(production: pd.DataFrame) -> list[str]:
    """oil_bbl and gas_mcf are never below zero (missing values are not checked here)."""
    problems = []
    for column in ("oil_bbl", "gas_mcf"):
        negative = production[column] < 0
        if negative.any():
            problems.append(
                f"production: {int(negative.sum())} rows have a negative {column} "
                f"(e.g. {_rows(production, negative)})."
            )
    return problems


# ---------------------------------------------------------------------------
# 4. Valid months and district
# ---------------------------------------------------------------------------

def check_valid_months(df: pd.DataFrame, table: str, today: dt.date | None = None) -> list[str]:
    """year_month is present, the first day of a month, and not after today."""
    today = today or dt.date.today()
    months = pd.to_datetime(df["year_month"])
    problems = []

    missing = months.isna()
    if missing.any():
        problems.append(f"{table}: {int(missing.sum())} rows have no year_month.")

    not_first = months.notna() & (months != months.dt.to_period("M").dt.to_timestamp())
    if not_first.any():
        problems.append(
            f"{table}: {int(not_first.sum())} rows have a year_month that is not the first day "
            f"of a month (e.g. {_examples(df.loc[not_first, 'year_month'].unique())})."
        )

    future = months > pd.Timestamp(today)
    if future.any():
        problems.append(
            f"{table}: {int(future.sum())} rows have a year_month after today ({today}) "
            f"(e.g. {_examples(df.loc[future, 'year_month'].unique())})."
        )

    if table == "prices":  # prices has one row per month
        repeated = months.notna() & months.duplicated(keep=False)
        if repeated.any():
            problems.append(
                f"prices: {months[repeated].nunique()} months appear more than once "
                f"(e.g. {_examples(df.loc[repeated, 'year_month'].unique())})."
            )
    return problems


def check_valid_district(df: pd.DataFrame, table: str, districts: tuple[str, ...] = DISTRICTS) -> list[str]:
    """district is an expected district, oil_gas_code is O or G, and lease_key matches both.

    lease_key = district + lease number + oil/gas code (data rule 1), e.g. "08-12345-O".
    For leases the lease number in the key must also match lease_number.
    """
    problems = []

    bad_district = ~df["district"].isin(districts)
    if bad_district.any():
        problems.append(
            f"{table}: {int(bad_district.sum())} rows have a district other than "
            f"{_examples(districts)} (found {_examples(df.loc[bad_district, 'district'].unique())})."
        )

    bad_code = ~df["oil_gas_code"].isin(OIL_GAS_CODES)
    if bad_code.any():
        problems.append(
            f"{table}: {int(bad_code.sum())} rows have an oil_gas_code other than O or G "
            f"(found {_examples(df.loc[bad_code, 'oil_gas_code'].unique())})."
        )

    if "lease_number" in df.columns:
        expected = df["district"] + "-" + df["lease_number"] + "-" + df["oil_gas_code"]
        key_ok = df["lease_key"] == expected
    else:  # production has no lease_number column: any number between district and code
        key_ok = pd.Series(
            [
                isinstance(key, str) and bool(LEASE_KEY.match(key))
                and key.split("-")[0] == district and key.split("-")[2] == code
                for key, district, code in zip(df["lease_key"], df["district"], df["oil_gas_code"])
            ],
            index=df.index,
        )
    key_ok = key_ok.fillna(False).astype(bool)
    if not key_ok.all():
        problems.append(
            f"{table}: {int((~key_ok).sum())} rows have a lease_key that doesn't match their "
            f"district and oil_gas_code (expected district-lease number-code, "
            f"e.g. {_examples(df.loc[~key_ok, 'lease_key'].unique())})."
        )
    return problems


# ---------------------------------------------------------------------------
# 5. Every production lease is in leases
# ---------------------------------------------------------------------------

def check_production_leases_in_leases(production: pd.DataFrame, leases: pd.DataFrame) -> list[str]:
    """Every lease_key in production has a row in leases."""
    missing = sorted(set(production["lease_key"].dropna()) - set(leases["lease_key"].dropna()))
    if not missing:
        return []
    return [f"production: {len(missing)} leases are not in leases (e.g. {_examples(missing)})."]


# ---------------------------------------------------------------------------
# 6. is_complete matches the cut-off
# ---------------------------------------------------------------------------

def cut_off_month(production: pd.DataFrame) -> dt.date:
    """The latest complete month from the cut-off module (pipeline/latest_complete_month.py)."""
    con = duckdb.connect()
    con.register("production", production)
    return latest_complete_month(con, table="production")


def check_is_complete_matches_cut_off(production: pd.DataFrame, cut_off: dt.date) -> list[str]:
    """is_complete is True up to and including the cut-off month and False after it.

    Rows with no year_month should be False, as the cut-off module flags them.
    """
    months = pd.to_datetime(production["year_month"])
    expected = (months <= pd.Timestamp(cut_off)).fillna(False)
    wrong = production["is_complete"].astype(bool) != expected
    if not wrong.any():
        return []
    wrong_true = wrong & production["is_complete"].astype(bool)
    wrong_false = wrong & ~production["is_complete"].astype(bool)
    parts = []
    if wrong_true.any():
        parts.append(
            f"{int(wrong_true.sum())} rows after it are marked complete "
            f"(e.g. {_rows(production, wrong_true)})"
        )
    if wrong_false.any():
        parts.append(
            f"{int(wrong_false.sum())} rows on or before it are marked incomplete "
            f"(e.g. {_rows(production, wrong_false)})"
        )
    return [f"production: is_complete doesn't match the cut-off month {cut_off:%Y-%m}: {'; '.join(parts)}."]


# ---------------------------------------------------------------------------
# All checks
# ---------------------------------------------------------------------------

def run_all_checks(
    production: pd.DataFrame,
    leases: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    today: dt.date | None = None,
) -> None:
    """Run every check and raise DataQualityError listing all problems found.

    Columns and types are checked first; if they are wrong the other checks
    can't run reliably, so only those problems are reported.
    """
    tables = {"production": production, "leases": leases}
    if prices is not None:
        tables["prices"] = prices

    problems = []
    for name, df in tables.items():
        problems += check_columns_and_types(df, name)
    if problems:
        _raise(problems)

    problems += check_no_duplicate_lease_months(production)
    problems += check_one_row_per_lease(leases)
    problems += check_no_negative_volumes(production)
    for name, df in tables.items():
        problems += check_valid_months(df, name, today) if "year_month" in df.columns else []
    problems += check_valid_district(production, "production")
    problems += check_valid_district(leases, "leases")
    problems += check_production_leases_in_leases(production, leases)
    try:
        problems += check_is_complete_matches_cut_off(production, cut_off_month(production))
    except ValueError as error:
        problems.append(f"production: couldn't work out the cut-off month to check is_complete ({error}).")
    if problems:
        _raise(problems)


def _raise(problems: list[str]) -> None:
    lines = "\n".join(f"- {p}" for p in problems)
    raise DataQualityError(f"{len(problems)} data-quality problem(s) found:\n{lines}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Data-quality checks on the processed tables.")
    parser.add_argument(
        "--production", type=Path, default=DEFAULT_PRODUCTION, help="production table (Parquet)"
    )
    parser.add_argument("--leases", type=Path, default=DEFAULT_LEASES, help="leases table (Parquet)")
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES, help="prices table (CSV)")
    args = parser.parse_args(argv)

    production = pd.read_parquet(args.production)
    leases = pd.read_parquet(args.leases)
    prices = pd.read_csv(args.prices, parse_dates=["year_month"])
    try:
        run_all_checks(production, leases, prices)
    except DataQualityError as error:
        raise SystemExit(str(error)) from None
    print(
        f"All data-quality checks passed: production {len(production):,} rows, "
        f"leases {len(leases):,} rows, prices {len(prices):,} rows."
    )


if __name__ == "__main__":
    main()
