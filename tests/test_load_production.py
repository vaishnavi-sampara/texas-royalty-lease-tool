"""Tests for pipeline/load_production.py, using the sample data in data/sample/."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.load_production import (
    DATA_CONTRACT_COLUMNS,
    cut_off_month,
    load_production,
    save_production,
)

SAMPLE_RAW = Path("data/sample/raw/lease_cycle_sample.dsv")
SAMPLE_PRODUCTION = Path("data/sample/production.parquet")
SAMPLE_INFO = json.loads(Path("data/sample/sample_info.json").read_text())

START_MONTH = SAMPLE_INFO["start_year"] * 100 + 1
LATEST_COMPLETE = pd.Timestamp(SAMPLE_INFO["latest_complete_month"])


def load_sample() -> pd.DataFrame:
    return load_production(SAMPLE_RAW, START_MONTH, SAMPLE_INFO["latest_complete_month"])


def test_matches_sample_production():
    expected = pd.read_parquet(SAMPLE_PRODUCTION)
    pd.testing.assert_frame_equal(load_sample(), expected)


def test_blank_district_name_falls_back_to_district_no(tmp_path):
    # Blank DISTRICT_NAME counts as District 08 only when DISTRICT_NO is '10'
    lines = SAMPLE_RAW.read_text().splitlines()
    header = lines[0].split("}")
    col = {name: i for i, name in enumerate(header)}
    producing = next(
        line.split("}") for line in lines[1:]
        if int(line.split("}")[col["CYCLE_YEAR_MONTH"]]) >= START_MONTH
        and float(line.split("}")[col["LEASE_OIL_PROD_VOL"]] or 0) > 0
    )
    rows = []
    for district_no, lease_no in [("10", "900001"), ("08", "900002")]:
        row = list(producing)
        row[col["DISTRICT_NAME"]], row[col["DISTRICT_NO"]], row[col["LEASE_NO"]] = "", district_no, lease_no
        rows.append("}".join(row))
    raw = tmp_path / "lease_cycle.dsv"
    raw.write_text("\n".join([lines[0], *rows]) + "\n")

    keys = set(load_production(raw, START_MONTH, SAMPLE_INFO["latest_complete_month"])["lease_key"])
    code = producing[col["OIL_GAS_CODE"]]
    assert keys == {f"08-900001-{code}"}


def test_schema_and_lease_key():
    df = load_sample()
    assert list(df.columns) == DATA_CONTRACT_COLUMNS
    assert (df["district"] == SAMPLE_INFO["district"]).all()
    assert df["lease_key"].str.match(r"^08-\d+-[OG]$").all()
    assert not df.duplicated(["lease_key", "year_month"]).any()


def test_months_and_is_complete():
    df = load_sample()
    assert df["year_month"].min() == pd.Timestamp(f"{SAMPLE_INFO['start_year']}-01")
    assert df.loc[df["is_complete"], "year_month"].max() == LATEST_COMPLETE
    assert df.loc[~df["is_complete"], "year_month"].min() == LATEST_COMPLETE + pd.DateOffset(months=1)


def test_never_producing_leases_dropped():
    raw = pd.read_csv(SAMPLE_RAW, sep="}", quoting=csv.QUOTE_NONE, dtype={"LEASE_NO": str})
    volumes = ["LEASE_OIL_PROD_VOL", "LEASE_COND_PROD_VOL", "LEASE_GAS_PROD_VOL", "LEASE_CSGD_PROD_VOL"]
    raw_keys = "08-" + raw["LEASE_NO"] + "-" + raw["OIL_GAS_CODE"]
    dropped = set(raw_keys) - set(load_sample()["lease_key"])

    assert raw_keys.nunique() == SAMPLE_INFO["leases_chosen"]
    assert len(dropped) == SAMPLE_INFO["leases_never_producing"]
    assert (raw.loc[raw_keys.isin(dropped), volumes] == 0).all().all()


def test_is_complete_defaults_to_the_cut_off():
    # With no month passed in, the cut-off finds July 2026 on the sample.
    pd.testing.assert_frame_equal(load_production(SAMPLE_RAW), pd.read_parquet(SAMPLE_PRODUCTION))
    assert cut_off_month(load_sample()) == LATEST_COMPLETE.date()


def test_passed_in_month_overrides_the_cut_off():
    df = load_production(SAMPLE_RAW, latest_complete_month="2026-05")
    assert df.loc[df["is_complete"], "year_month"].max() == pd.Timestamp("2026-05")


def test_start_month_filter():
    df = load_production(SAMPLE_RAW, start_month=202001)
    assert df["year_month"].min() == pd.Timestamp("2020-01")


def test_no_rows_raises():
    with pytest.raises(ValueError, match="No District 08 rows"):
        load_production(SAMPLE_RAW, start_month=202701)


def test_save_writes_readable_parquet(tmp_path):
    out = tmp_path / "processed" / "production.parquet"
    df = save_production(SAMPLE_RAW, out, SAMPLE_INFO["latest_complete_month"])
    loaded = pd.read_parquet(out)
    assert len(loaded) == len(df) == SAMPLE_INFO["production_rows"]
