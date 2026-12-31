"""Unit tests for forecasting/tuning_backtest.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.backtest import holdout_start, run_backtest
from forecasting.lease_forecast import forecast_lease
from forecasting.tuning_backtest import (
    FORECAST_COLUMNS,
    OLD_PEAK_FRACTION,
    caution_table,
    compare_tuning,
    main,
    old_forecast,
    score_tuning,
    status_shares,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRODUCTION = ROOT / "data" / "sample" / "production.parquet"


@pytest.fixture(scope="module")
def few_leases() -> pd.DataFrame:
    """Every sixth lease of the District 08 sample."""
    production = pd.read_parquet(SAMPLE_PRODUCTION)
    keys = sorted(production["lease_key"].unique())[::6]
    return production[production["lease_key"].isin(keys)]


@pytest.fixture(scope="module")
def forecasts(few_leases) -> pd.DataFrame:
    return compare_tuning(few_leases)


def make_forecasts(rows: list[tuple]) -> pd.DataFrame:
    """Forecast table from (lease_key, stream, status, reasons, months_reported, before, after, actual)."""
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def test_before_is_the_old_backtest(few_leases, forecasts):
    old, _ = run_backtest(few_leases, forecast=old_forecast, peak_fraction=OLD_PEAK_FRACTION)
    before = forecasts.dropna(subset="before").set_index(["lease_key", "stream"])["before"]
    old = old.dropna(subset="forecast").set_index(["lease_key", "stream"])["forecast"]
    assert len(before) > 10
    assert before.to_dict() == pytest.approx(old.to_dict())


def test_after_is_the_final_forecast_without_the_test_months(few_leases, forecasts):
    cut_off = few_leases.loc[few_leases["is_complete"], "year_month"].max()
    train_end = holdout_start(cut_off) - pd.DateOffset(months=1)
    checked = 0
    for lease_key, rows in forecasts.groupby("lease_key"):
        production = few_leases[few_leases["lease_key"] == lease_key]
        result = forecast_lease(production, train_end, months=12)
        for row, stream in zip(rows.sort_values("stream", ascending=False).itertuples(), ["oil", "gas"]):
            assert row.stream == stream
            expected = result.summary.set_index("stream").loc[stream]
            assert row.status == expected["status"]
            assert row.after == pytest.approx(expected["remaining"], nan_ok=True)
            checked += 1
    assert checked == len(forecasts)


def test_two_workers_give_the_same_answer(few_leases, forecasts):
    pd.testing.assert_frame_equal(compare_tuning(few_leases, workers=2), forecasts, check_dtype=False)


def test_scores():
    table = score_tuning(make_forecasts([
        ("a-O", "oil", "ok", "", 12, 250.0, 110.0, 100.0),        # +150% before, +10% after
        ("b-O", "oil", "ok", "", 12, 60.0, 70.0, 100.0),          # -40%, -30%
        ("c-G", "oil", "caution", "poor_fit", 12, 40.0, 40.0, 100.0),   # -60%, -60%
        ("d-O", "oil", "ok", "", 12, np.nan, 100.0, 100.0),       # no old forecast: not scored
        ("e-O", "oil", "ok", "", 12, 100.0, np.nan, 100.0),       # no new forecast: not scored
        ("f-O", "oil", "ok", "", 12, 100.0, 100.0, 0.0),          # nothing produced: not scored
    ])).set_index(["group", "version"])
    before, after = table.loc[("all", "before")], table.loc[("all", "after")]
    assert before["leases"] == after["leases"] == 3
    assert (before["mdape"], after["mdape"]) == pytest.approx((0.6, 0.3))
    assert (before["median_bias"], after["median_bias"]) == pytest.approx((-0.4, -0.3))
    assert (before["big_miss"], after["big_miss"]) == pytest.approx((2 / 3, 1 / 3))
    assert (before["over_double"], after["over_double"]) == pytest.approx((1 / 3, 0))
    assert table.loc[("oil lease", "after"), "leases"] == 2
    assert table.loc[("gas lease", "after"), "leases"] == 1


def test_caution_table():
    table = caution_table(make_forecasts([
        ("a-O", "oil", "ok", "", 12, 1.0, 110.0, 100.0),
        ("b-O", "oil", "ok", "", 12, 1.0, 200.0, 100.0),
        ("c-O", "oil", "caution", "poor_fit recent_zero", 12, 1.0, 300.0, 100.0),
        ("d-O", "oil", "caution", "poor_fit", 12, 1.0, 100.0, 100.0),
        ("e-O", "oil", "caution", "shut_in", 12, 1.0, 0.0, 100.0),       # counted on its own
        ("f-O", "oil", "caution", "poor_fit", 11, 1.0, 900.0, 100.0),    # a test month is missing
    ])).set_index("caution")
    assert table["streams"].to_dict() == {"none": 2, "any": 2, "poor_fit": 2, "recent_zero": 1}
    assert table["big_miss"].to_dict() == {"none": 0.5, "any": 0.5, "poor_fit": 0.5, "recent_zero": 1}


def test_status_shares_take_the_worse_stream():
    shares = status_shares(make_forecasts([
        ("a-O", "oil", "ok", "", 12, 1.0, 1.0, 1.0),
        ("a-O", "gas", "caution", "poor_fit", 12, 1.0, 1.0, 1.0),
        ("b-O", "oil", "ok", "", 12, 1.0, 1.0, 1.0),
        ("b-O", "gas", "ok", "", 12, 1.0, 1.0, 1.0),
    ]))
    assert shares.to_dict() == {"ok": 0.5, "caution": 0.5, "no_forecast": 0}


def test_main_writes_the_tables(few_leases, tmp_path, capsys):
    keys = sorted(few_leases["lease_key"].unique())[:12]
    path = tmp_path / "production.parquet"
    few_leases[few_leases["lease_key"].isin(keys)].to_parquet(path)
    main(["--input", str(path), "--output-dir", str(tmp_path / "out"), "--workers", "1"])
    assert "Share of leases by status" in capsys.readouterr().out
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"forecasts.csv", "scores.csv", "cautions.csv"}
