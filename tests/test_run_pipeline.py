"""End-to-end test of pipeline/run_pipeline.py on the sample data."""

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.run_pipeline import main, run_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
SAMPLE_INFO = json.loads((SAMPLE / "sample_info.json").read_text())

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
def raw_prices(tmp_path):
    wti = tmp_path / "raw" / "wti.csv"
    henry_hub = tmp_path / "raw" / "henry_hub.csv"
    wti.parent.mkdir()
    wti.write_text(WTI_CSV, encoding="utf-8")
    henry_hub.write_text(HENRY_HUB_CSV, encoding="utf-8")
    return wti, henry_hub


@pytest.fixture
def run(tmp_path, raw_prices):
    out = tmp_path / "processed"
    vintage = run_pipeline(
        SAMPLE / "raw" / "lease_cycle_sample.dsv",
        *raw_prices,
        output_dir=out,
        rrc_download_date=dt.date(2026, 11, 10),
        run_date=dt.date(2026, 12, 8),
    )
    return out, vintage


def test_writes_every_processed_table(run):
    out, _ = run
    assert sorted(p.name for p in out.iterdir()) == ["prices.csv", "production.parquet", "vintage.json"]


def test_production_matches_the_sample(run):
    out, _ = run
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "production.parquet"), pd.read_parquet(SAMPLE / "production.parquet")
    )


def test_is_complete_comes_from_the_cut_off(run):
    out, _ = run
    production = pd.read_parquet(out / "production.parquet")
    latest = pd.Timestamp(SAMPLE_INFO["latest_complete_month"])  # 2026-07, from the cut-off
    assert production.loc[production.is_complete, "year_month"].max() == latest
    assert (production.loc[~production.is_complete, "year_month"] > latest).all()


def test_cut_off_follows_the_data_not_a_fixed_month(tmp_path, raw_prices):
    # Keep the raw rows up to June 2026 and zero-fill June, as RRC does for months not
    # reported yet. The cut-off must move to May and flag June incomplete, which a
    # hard-coded July 2026 would get wrong.
    lines = (SAMPLE / "raw" / "lease_cycle_sample.dsv").read_text().splitlines(keepends=True)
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

    vintage = run_pipeline(short, *raw_prices, output_dir=tmp_path / "processed")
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
        "latest_complete_month": "2026-07",
        "run_date": "2026-12-08",
    }
    assert vintage == expected
    assert json.loads((out / "vintage.json").read_text()) == expected


def test_vintage_without_a_download_date(tmp_path, raw_prices):
    vintage = run_pipeline(SAMPLE / "raw" / "lease_cycle_sample.dsv", *raw_prices, output_dir=tmp_path)
    assert vintage["rrc_download_date"] is None
    assert vintage["run_date"] == dt.date.today().isoformat()


def test_command_line(tmp_path, raw_prices, capsys):
    out = tmp_path / "processed"
    main([
        "--lease-cycle", str(SAMPLE / "raw" / "lease_cycle_sample.dsv"),
        "--wti", str(raw_prices[0]),
        "--henry-hub", str(raw_prices[1]),
        "--output-dir", str(out),
        "--rrc-download-date", "2026-11-10",
    ])
    assert json.loads((out / "vintage.json").read_text())["rrc_download_date"] == "2026-11-10"
    printed = capsys.readouterr().out
    assert "19,208 rows for 190 leases, complete through 2026-07" in printed


def test_command_line_rejects_a_bad_date(tmp_path):
    with pytest.raises(SystemExit):
        main(["--output-dir", str(tmp_path), "--rrc-download-date", "10/11/2026"])
