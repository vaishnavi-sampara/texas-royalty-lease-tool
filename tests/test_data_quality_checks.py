import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from pipeline.data_quality_checks import (
    DataQualityError,
    check_columns_and_types,
    check_is_complete_matches_cut_off,
    check_no_duplicate_lease_months,
    check_no_negative_volumes,
    check_one_row_per_lease,
    check_production_leases_in_leases,
    check_valid_district,
    check_valid_months,
    cut_off_month,
    main,
    run_all_checks,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
PRICES = ROOT / "data" / "processed" / "prices.csv"
TODAY = dt.date(2026, 12, 4)  # fixed so the "not in the future" check doesn't depend on the run date
CUT_OFF = dt.date(2026, 7, 1)  # latest complete month of the sample (sample_info.json)


@pytest.fixture
def production() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE / "production.parquet")


@pytest.fixture
def leases() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE / "leases.parquet")


@pytest.fixture
def prices() -> pd.DataFrame:
    return pd.read_csv(PRICES, parse_dates=["year_month"])


# --- The sample passes every check -------------------------------------------

def test_sample_passes_all_checks(production, leases, prices):
    run_all_checks(production, leases, prices, today=TODAY)  # raises if any check fails


def test_cut_off_on_the_sample_is_july_2026(production):
    assert cut_off_month(production) == CUT_OFF


@pytest.mark.parametrize("table", ["production", "leases", "prices"])
def test_sample_has_contract_columns_and_types(table, production, leases, prices):
    df = {"production": production, "leases": leases, "prices": prices}[table]
    assert check_columns_and_types(df, table) == []


# --- 1. Required columns and types --------------------------------------------

def test_missing_column_is_reported(production):
    problems = check_columns_and_types(production.drop(columns="gas_mcf"), "production")
    assert problems == ["production: missing required column 'gas_mcf'."]


def test_wrong_type_is_reported(production):
    broken = production.assign(oil_bbl=production.oil_bbl.astype(str))
    problems = check_columns_and_types(broken, "production")
    assert len(problems) == 1 and "'oil_bbl' should be float" in problems[0]


def test_month_stored_as_text_is_reported(production):
    broken = production.assign(year_month=production.year_month.dt.strftime("%Y-%m-%d"))
    problems = check_columns_and_types(broken, "production")
    assert len(problems) == 1 and "'year_month' should be date" in problems[0]


def test_wells_as_float_is_reported(leases):
    problems = check_columns_and_types(leases.assign(wells=leases.wells.astype(float)), "leases")
    assert len(problems) == 1 and "'wells' should be int" in problems[0]


def test_dates_and_text_with_gaps_are_accepted(production):
    # year_month as Python dates (the contract type) and a text column with a missing value are fine.
    ok = production.assign(
        year_month=production.year_month.dt.date,
        lease_key=production.lease_key.astype(object).where(production.index != 0, None),
    )
    assert check_columns_and_types(ok, "production") == []


def test_extra_columns_are_allowed(production):
    assert check_columns_and_types(production.assign(note="x"), "production") == []


# --- 2. No duplicate lease-months ---------------------------------------------

def test_duplicate_lease_month_is_reported(production):
    broken = pd.concat([production, production.iloc[[5]]], ignore_index=True)
    problems = check_no_duplicate_lease_months(broken)
    assert len(problems) == 1
    assert "1 lease-months appear more than once" in problems[0]
    assert production.lease_key[5] in problems[0]


def test_same_lease_in_different_months_is_not_a_duplicate(production):
    assert check_no_duplicate_lease_months(production) == []


def test_duplicate_lease_in_leases_is_reported(leases):
    broken = pd.concat([leases, leases.iloc[[0]]], ignore_index=True)
    problems = check_one_row_per_lease(broken)
    assert problems == [f"leases: 1 lease_keys appear more than once (e.g. {leases.lease_key[0]})."]


# --- 3. No negative volumes ---------------------------------------------------

@pytest.mark.parametrize("column", ["oil_bbl", "gas_mcf"])
def test_negative_volume_is_reported(production, column):
    broken = production.copy()
    broken.loc[[3, 7], column] = -1.0
    problems = check_no_negative_volumes(broken)
    assert len(problems) == 1 and f"2 rows have a negative {column}" in problems[0]


def test_zero_and_missing_volumes_are_not_negative(production):
    ok = production.copy()
    ok.loc[0, "oil_bbl"] = 0.0
    ok.loc[1, "gas_mcf"] = None
    assert check_no_negative_volumes(ok) == []


# --- 4. Valid months and district ---------------------------------------------

def test_month_not_on_the_first_day_is_reported(production):
    broken = production.copy()
    broken.loc[0, "year_month"] = pd.Timestamp("2015-01-15")
    problems = check_valid_months(broken, "production", TODAY)
    assert len(problems) == 1 and "1 rows have a year_month that is not the first day" in problems[0]


def test_month_with_a_time_is_reported(production):
    broken = production.copy()
    broken.loc[0, "year_month"] = pd.Timestamp("2015-01-01 12:00")
    assert len(check_valid_months(broken, "production", TODAY)) == 1


def test_missing_month_is_reported(production):
    broken = production.copy()
    broken.loc[0, "year_month"] = pd.NaT
    assert check_valid_months(broken, "production", TODAY) == ["production: 1 rows have no year_month."]


def test_future_month_is_reported(production):
    broken = production.copy()
    broken.loc[0, "year_month"] = pd.Timestamp("2027-01-01")
    problems = check_valid_months(broken, "production", TODAY)
    assert len(problems) == 1 and "after today (2026-12-04)" in problems[0]


def test_repeated_price_month_is_reported(prices):
    broken = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    problems = check_valid_months(broken, "prices", TODAY)
    assert len(problems) == 1 and "prices: 1 months appear more than once" in problems[0]


def test_wrong_district_is_reported(production):
    # District code '10' instead of the official name '08' (the DISTRICT_NO mix-up).
    broken = production.assign(district="10")
    problems = check_valid_district(broken, "production")
    assert any("rows have a district other than 08 (found 10)" in p for p in problems)


def test_lease_key_not_matching_district_is_reported(production):
    broken = production.copy()
    broken.loc[0, "lease_key"] = "10" + broken.loc[0, "lease_key"][2:]
    problems = check_valid_district(broken, "production")
    assert len(problems) == 1 and "1 rows have a lease_key that doesn't match" in problems[0]


def test_lease_key_not_matching_oil_gas_code_is_reported(leases):
    broken = leases.copy()
    broken.loc[0, "oil_gas_code"] = "G" if broken.loc[0, "oil_gas_code"] == "O" else "O"
    problems = check_valid_district(broken, "leases")
    assert len(problems) == 1 and "lease_key that doesn't match" in problems[0]


def test_lease_key_not_matching_lease_number_is_reported(leases):
    broken = leases.copy()
    broken.loc[0, "lease_number"] = "99999999"
    problems = check_valid_district(broken, "leases")
    assert len(problems) == 1 and "lease_key that doesn't match" in problems[0]


def test_invalid_oil_gas_code_is_reported(production):
    broken = production.copy()
    broken.loc[0, "oil_gas_code"] = "X"
    problems = check_valid_district(broken, "production")
    assert any("1 rows have an oil_gas_code other than O or G (found X)" in p for p in problems)


# --- 5. Every production lease is in leases -----------------------------------

def test_production_lease_missing_from_leases_is_reported(production, leases):
    missing = leases.lease_key[0]
    problems = check_production_leases_in_leases(production, leases.iloc[1:])
    assert problems == [f"production: 1 leases are not in leases (e.g. {missing})."]


def test_extra_lease_in_leases_is_fine(production, leases):
    without_first = production[production.lease_key != leases.lease_key[0]]
    assert check_production_leases_in_leases(without_first, leases) == []


# --- 6. is_complete matches the cut-off ---------------------------------------

def test_month_after_cut_off_marked_complete_is_reported(production):
    broken = production.copy()
    after = broken.year_month > pd.Timestamp(CUT_OFF)
    broken.loc[after, "is_complete"] = True
    problems = check_is_complete_matches_cut_off(broken, CUT_OFF)
    assert len(problems) == 1
    assert "doesn't match the cut-off month 2026-07" in problems[0]
    assert f"{int(after.sum())} rows after it are marked complete" in problems[0]


def test_month_before_cut_off_marked_incomplete_is_reported(production):
    broken = production.copy()
    broken.loc[0, "is_complete"] = False
    problems = check_is_complete_matches_cut_off(broken, CUT_OFF)
    assert len(problems) == 1 and "1 rows on or before it are marked incomplete" in problems[0]


def test_flags_written_with_an_old_cut_off_are_reported(production):
    # A loader with a hard-coded month two months too early.
    broken = production.assign(is_complete=production.year_month <= pd.Timestamp("2026-05-01"))
    problems = check_is_complete_matches_cut_off(broken, CUT_OFF)
    assert len(problems) == 1 and "marked incomplete" in problems[0]


# --- All checks together ------------------------------------------------------

def test_run_all_checks_lists_every_problem(production, leases, prices):
    broken = production.copy()
    broken.loc[0, "oil_bbl"] = -5.0
    broken = pd.concat([broken, broken.iloc[[1]]], ignore_index=True)
    with pytest.raises(DataQualityError) as error:
        run_all_checks(broken, leases.iloc[1:], prices, today=TODAY)
    message = str(error.value)
    assert message.startswith("3 data-quality problem(s) found:")
    assert "negative oil_bbl" in message
    assert "appear more than once" in message
    assert "not in leases" in message


def test_run_all_checks_stops_at_missing_columns(production, leases):
    with pytest.raises(DataQualityError, match="missing required column 'is_complete'") as error:
        run_all_checks(production.drop(columns="is_complete"), leases, today=TODAY)
    assert str(error.value).startswith("1 data-quality problem(s) found:")


def test_run_all_checks_reports_when_the_cut_off_cannot_be_found(production, leases):
    short = production[production.year_month >= pd.Timestamp("2026-06-01")]  # 6 months only
    with pytest.raises(DataQualityError, match="couldn't work out the cut-off month"):
        run_all_checks(short, leases, today=TODAY)


# --- Command line -------------------------------------------------------------

def test_main_passes_on_the_sample(capsys):
    main([
        "--production", str(SAMPLE / "production.parquet"),
        "--leases", str(SAMPLE / "leases.parquet"),
        "--prices", str(PRICES),
    ])
    assert "All data-quality checks passed: production 19,208 rows" in capsys.readouterr().out


def test_main_exits_with_the_problems(tmp_path, production):
    broken = tmp_path / "production.parquet"
    production.assign(district="10").to_parquet(broken, index=False)
    with pytest.raises(SystemExit) as error:
        main([
            "--production", str(broken),
            "--leases", str(SAMPLE / "leases.parquet"),
            "--prices", str(PRICES),
        ])
    assert "district other than 08" in str(error.value)
