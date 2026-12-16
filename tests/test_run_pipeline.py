"""End-to-end test of pipeline/run_pipeline.py on the sample data."""

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.data_quality_checks import DataQualityError
from pipeline.run_pipeline import main, read_extract_dates, run_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
SAMPLE_INFO = json.loads((SAMPLE / "sample_info.json").read_text())
SAMPLE_LEASE_CYCLE = SAMPLE / "raw" / "lease_cycle_sample.dsv"
SAMPLE_WELLS = SAMPLE / "raw" / "well_completion_sample.dsv"

# The RRC date range table, copied from the Oct 2026 dump (the sample has no copy).
DATE_RANGE_DSV = (
    "OLDEST_PROD_CYCLE_YEAR_MONTH}NEWEST_PROD_CYCLE_YEAR_MONTH}NEWEST_SCHED_CYCLE_YEAR_MONTH}"
    "GAS_EXTRACT_DATE}OIL_EXTRACT_DATE\n"
    "199301}202608}202611}20-OCT-26}20-OCT-26\n"
)

# Small EIA downloads in the same format as the real files (the sample has no raw price files).
WTI_CSV = """Cushing OK WTI Spot Price FOB
https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RWTC&f=M
Data Source: Thomson Reuters
Month,Cushing OK WTI Spot Price FOB  Dollars per Barrel
Jul 2026,71.20
Aug 2026,69.85
Sep 2026,72.40
"""
HENRY_HUB_CSV = """Henry Hub Natural Gas Spot Price
https://www.eia.gov/dnav/ng/hist/rngwhhdM.htm
Data Source: Thomson Reuters
Month,Henry Hub Natural Gas Spot Price Dollars per Million Btu
Jul 2026,3.10
Aug 2026,2.95
"""


@pytest.fixture
def raw_files(tmp_path):
    """The raw inputs after the lease cycle table: wells, date range, WTI, Henry Hub."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "date_range.dsv").write_text(DATE_RANGE_DSV)
    (raw / "wti.csv").write_text(WTI_CSV, encoding="utf-8")
    (raw / "henry_hub.csv").write_text(HENRY_HUB_CSV, encoding="utf-8")
    return SAMPLE_WELLS, raw / "date_range.dsv", raw / "wti.csv", raw / "henry_hub.csv"


@pytest.fixture
def run(tmp_path, raw_files):
    out = tmp_path / "processed"
    vintage = run_pipeline(
        SAMPLE_LEASE_CYCLE,
        *raw_files,
        output_dir=out,
        rrc_download_date=dt.date(2026, 11, 10),
        run_date=dt.date(2026, 12, 8),
    )
    return out, vintage


def test_writes_every_processed_table(run):
    out, _ = run
    assert sorted(p.name for p in out.iterdir()) == [
        "leases.parquet", "prices.csv", "production.parquet", "vintage.json"
    ]


def test_production_matches_the_sample(run):
    out, _ = run
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "production.parquet"), pd.read_parquet(SAMPLE / "production.parquet")
    )


def test_leases_match_the_sample(run):
    out, _ = run
    expected = pd.read_parquet(SAMPLE / "leases.parquet").sort_values("lease_key").reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_parquet(out / "leases.parquet"), expected)


@pytest.fixture
def duplicated_row(tmp_path):
    """The raw sample with its last row of a producing lease repeated."""
    lines = SAMPLE_LEASE_CYCLE.read_text().splitlines(keepends=True)
    header = lines[0].rstrip("\n").split("}")
    producing = set(pd.read_parquet(SAMPLE / "leases.parquet")["lease_number"])
    row = next(
        line for line in reversed(lines[1:])
        if line.split("}")[header.index("LEASE_NO")] in producing
        and line.split("}")[header.index("CYCLE_YEAR_MONTH")] >= "201501"
    )
    path = tmp_path / "lease_cycle_duplicated.dsv"
    path.write_text("".join([*lines, row]))
    return path


def test_bad_run_fails_the_data_quality_checks(duplicated_row, raw_files, tmp_path):
    with pytest.raises(DataQualityError, match="1 data-quality problem"):
        run_pipeline(duplicated_row, *raw_files, output_dir=tmp_path / "processed")


def test_command_line_exits_with_the_problems(duplicated_row, raw_files, tmp_path):
    wells, date_range, wti, henry_hub = map(str, raw_files)
    with pytest.raises(SystemExit, match="1 data-quality problem"):
        main([
            "--lease-cycle", str(duplicated_row), "--wells", wells, "--date-range", date_range,
            "--wti", wti, "--henry-hub", henry_hub, "--output-dir", str(tmp_path / "processed"),
        ])


def test_is_complete_comes_from_the_cut_off(run):
    out, _ = run
    production = pd.read_parquet(out / "production.parquet")
    latest = pd.Timestamp(SAMPLE_INFO["latest_complete_month"])  # 2026-07, from the cut-off
    assert production.loc[production.is_complete, "year_month"].max() == latest
    assert (production.loc[~production.is_complete, "year_month"] > latest).all()


def test_cut_off_follows_the_data_not_a_fixed_month(tmp_path, raw_files):
    # Keep the raw rows up to June 2026 and zero-fill June, as RRC does for months not
    # reported yet. The cut-off must move to May and flag June incomplete, which a
    # hard-coded July 2026 would get wrong.
    lines = SAMPLE_LEASE_CYCLE.read_text().splitlines(keepends=True)
    header = lines[0].rstrip("\n").split("}")
    month_col = header.index("CYCLE_YEAR_MONTH")
    volume_cols = [header.index(c) for c in header if c.endswith("_PROD_VOL")]
    kept = []
    for line in lines[1:]:
        fields = line.rstrip("\n").split("}")
        if fields[month_col] > "202606":
            continue
        if fields[month_col] == "202606":
            for i in volume_cols:
                fields[i] = "0"
        kept.append("}".join(fields) + "\n")
    short = tmp_path / "lease_cycle_to_june.dsv"
    short.write_text(lines[0] + "".join(kept))

    vintage = run_pipeline(short, *raw_files, output_dir=tmp_path / "processed")
    production = pd.read_parquet(tmp_path / "processed" / "production.parquet")
    june = production.year_month == pd.Timestamp("2026-06")
    assert vintage["latest_complete_month"] == "2026-05"
    assert june.any() and not production.loc[june, "is_complete"].any()
    assert production.loc[~june, "is_complete"].all()


def test_prices_written_in_contract_format(run):
    out, _ = run
    prices = pd.read_csv(out / "prices.csv")
    assert list(prices.columns) == ["year_month", "wti_usd_bbl", "henry_hub_usd_mmbtu"]
    assert list(prices.year_month) == ["2026-07-01", "2026-08-01", "2026-09-01"]
    assert prices.henry_hub_usd_mmbtu.isna().sum() == 1  # no Henry Hub price for Sep 2026


def test_vintage_file(run):
    out, vintage = run
    expected = {
        "rrc_download_date": "2026-11-10",
        "rrc_oil_extract_date": "2026-10-20",
        "rrc_gas_extract_date": "2026-10-20",
        "latest_complete_month": "2026-07",
        "run_date": "2026-12-08",
    }
    assert vintage == expected
    assert json.loads((out / "vintage.json").read_text()) == expected


def test_vintage_without_a_download_date(tmp_path, raw_files):
    vintage = run_pipeline(SAMPLE_LEASE_CYCLE, *raw_files, output_dir=tmp_path)
    assert vintage["rrc_download_date"] is None
    assert vintage["run_date"] == dt.date.today().isoformat()


def test_command_line(tmp_path, raw_files, capsys):
    out = tmp_path / "processed"
    main([
        "--lease-cycle", str(SAMPLE_LEASE_CYCLE),
        "--wells", str(raw_files[0]),
        "--date-range", str(raw_files[1]),
        "--wti", str(raw_files[2]),
        "--henry-hub", str(raw_files[3]),
        "--output-dir", str(out),
        "--rrc-download-date", "2026-11-10",
    ])
    assert json.loads((out / "vintage.json").read_text())["rrc_download_date"] == "2026-11-10"
    printed = capsys.readouterr().out
    assert "19,208 rows for 190 leases, complete through 2026-07" in printed
    assert "    190 leases" in printed
    assert "    all passed" in printed


def test_command_line_rejects_a_bad_date(tmp_path):
    with pytest.raises(SystemExit):
        main(["--output-dir", str(tmp_path), "--rrc-download-date", "10/11/2026"])


def test_extract_dates_read_from_the_dump(tmp_path):
    path = tmp_path / "date_range.dsv"
    path.write_text(DATE_RANGE_DSV.replace("}20-OCT-26}20-OCT-26", "}19-OCT-26}20-OCT-26"))
    assert read_extract_dates(path) == {"oil": dt.date(2026, 10, 20), "gas": dt.date(2026, 10, 19)}


def test_extract_dates_need_exactly_one_row(tmp_path):
    path = tmp_path / "date_range.dsv"
    path.write_text(DATE_RANGE_DSV + "199301}202609}202612}20-NOV-26}20-NOV-26\n")
    with pytest.raises(ValueError, match="found 2"):
        read_extract_dates(path)
