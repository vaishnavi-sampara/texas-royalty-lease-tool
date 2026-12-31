"""Unit tests for forecasting/lease_forecast.py.

The b limits and terminal decline here are test values, not recommendations.
"""

from dataclasses import astuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.arps_fits import (
    ArpsFit,
    arps_rate,
    fit_hyperbolic,
    fit_quality,
    monthly_nominal_decline,
)
from forecasting.backtest import cut_off_from_flags
from forecasting.lease_forecast import (
    FORECAST_MONTHS,
    GAP_HALF_LIFE,
    MONTHLY_COLUMNS,
    SUMMARY_COLUMNS,
    LeaseForecast,
    StreamForecast,
    fit_curve,
    forecast_lease,
    forecast_stream,
    forecast_volumes,
    main,
)
from valuation.engine import calculate_monthly_royalty


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRODUCTION = ROOT / "data" / "sample" / "production.parquet"

B_BOUNDS = (0, 1.5)
TERMINAL_DECLINE = 0.006


def month(i: int) -> pd.Timestamp:
    """Month number i counted from Jan 2020 (0 = 2020-01-01)."""
    return pd.Timestamp(2020 + i // 12, i % 12 + 1, 1)


def decline(start: float, months: int, rate: float = 0.95) -> list[float]:
    """start, start * rate, start * rate**2, ... for `months` months."""
    return [start * rate ** k for k in range(months)]


def make_lease(oil: list[float], gas: list[float]) -> pd.DataFrame:
    """One lease's rows in the production table, from Jan 2020."""
    return pd.DataFrame({
        "lease_key": "08-00001-O",
        "year_month": [month(i) for i in range(len(oil))],
        "oil_bbl": oil,
        "gas_mcf": gas,
    })


def run_lease(oil: list[float], gas: list[float], months: int = 24) -> LeaseForecast:
    """Forecast a made-up lease with its last month as the cut-off."""
    return forecast_lease(
        make_lease(oil, gas), month(len(oil) - 1), B_BOUNDS, TERMINAL_DECLINE, months
    )


def run_oil(volumes: list[float]) -> StreamForecast:
    """24-month forecast of an oil series that starts in Jan 2020. NaN is a missing month."""
    history = pd.Series(volumes, index=[month(i) for i in range(len(volumes))], dtype=float)
    return forecast_stream(history, "oil", B_BOUNDS, TERMINAL_DECLINE, months=24)


# --- a normal lease ---

def test_steady_decline_is_ok_and_continues():
    forecast = run_oil(decline(1000, 48))
    assert forecast.status == "ok"
    assert forecast.reasons == {}
    assert forecast.volumes == pytest.approx(decline(1000, 72)[48:], rel=1e-3)


def test_monthly_table_format():
    monthly = run_lease(decline(1000, 48), [0.0] * 48, months=FORECAST_MONTHS).monthly
    assert list(monthly.columns) == MONTHLY_COLUMNS
    assert (monthly["lease_key"] == "08-00001-O").all()
    assert list(monthly["year_month"]) == [month(i) for i in range(48, 48 + FORECAST_MONTHS)]


def test_eur_is_production_to_date_plus_forecast():
    oil, gas = decline(1000, 48), decline(5000, 48)
    result = run_lease(oil, gas)
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    summary = result.summary.set_index("stream")
    assert summary.loc["oil", "produced_to_date"] == pytest.approx(sum(oil))
    assert summary.loc["oil", "remaining"] == pytest.approx(result.monthly["oil_bbl"].sum())
    assert summary.loc["oil", "eur"] == pytest.approx(sum(oil) + result.monthly["oil_bbl"].sum())
    assert summary.loc["gas", "eur"] == pytest.approx(sum(gas) + result.monthly["gas_mcf"].sum())


def test_late_months_fall_at_the_terminal_decline():
    oil = list(arps_rate(np.arange(48), 1000, 0.1, 1.0, TERMINAL_DECLINE))
    volumes = run_lease(oil, [0.0] * 48, months=360).monthly["oil_bbl"].to_numpy()
    assert volumes[-1] / volumes[-2] == pytest.approx(np.exp(-TERMINAL_DECLINE))


def test_stream_that_never_produced_is_zero_and_ok():
    result = run_lease(decline(1000, 48), [0.0] * 48)
    assert result.status == "ok"
    assert (result.monthly["gas_mcf"] == 0).all()


def test_months_after_the_cut_off_are_ignored():
    df = make_lease(decline(1000, 48) + [0.0] * 3, [0.0] * 51)
    result = forecast_lease(df, month(47), B_BOUNDS, TERMINAL_DECLINE)
    assert result.status == "ok"
    assert result.monthly["year_month"].iloc[0] == month(48)


def test_cut_off_can_be_any_day_of_the_month():
    df = make_lease(decline(1000, 48), [0.0] * 48)
    result = forecast_lease(df, "2023-12-31", B_BOUNDS, TERMINAL_DECLINE)
    assert result.monthly["year_month"].iloc[0] == month(48)


# --- short histories ---

def test_under_6_producing_months_has_no_forecast():
    forecast = run_oil(decline(1000, 5))
    assert forecast.status == "no_forecast"
    assert "5, and at least 6 are needed" in forecast.reasons["too_few_months"]
    assert np.isnan(forecast.volumes).all()


def test_under_12_months_of_history_gets_a_caution():
    forecast = run_oil(decline(1000, 11))
    assert forecast.status == "caution"
    assert list(forecast.reasons) == ["short_history"]
    assert "only 11 months" in forecast.reasons["short_history"]
    assert run_oil(decline(1000, 12)).status == "ok"


def test_recent_restart_on_an_old_lease_gets_a_caution():
    # Shut in for 36 months, then 8 months of production.
    forecast = run_oil(decline(1000, 40) + [0.0] * 36 + decline(900, 8))
    assert forecast.status == "caution"
    assert list(forecast.reasons) == ["short_fit"]
    assert "only 8 months" in forecast.reasons["short_fit"]
    assert run_oil(decline(1000, 40) + [0.0] * 36 + decline(900, 12)).status == "ok"


def test_still_rising_has_no_forecast():
    forecast = run_oil([100 * k for k in range(1, 30)])
    assert forecast.status == "no_forecast"
    assert list(forecast.reasons) == ["peak_too_recent"]


# --- shut-ins ---

def test_shut_in_for_12_months_forecasts_zero():
    forecast = run_oil(decline(1000, 36) + [0.0] * 12)
    assert forecast.status == "caution"
    assert "since December 2022" in forecast.reasons["shut_in"]
    assert (forecast.volumes == 0).all()


def test_shut_in_for_3_months_assumes_a_restart():
    forecast = run_oil(decline(1000, 45) + [0.0] * 3)
    assert forecast.status == "caution"
    assert list(forecast.reasons) == ["recent_zero"]
    assert "since September 2023" in forecast.reasons["recent_zero"]
    assert (forecast.volumes > 0).all()


# --- zero months ---

def test_one_zero_month_is_ok():
    volumes = decline(1000, 48)
    volumes[20] = 0.0
    assert run_oil(volumes).status == "ok"


def test_4_zero_months_in_48_are_ok():
    volumes = decline(1000, 48)
    for i in (10, 15, 20, 25):
        volumes[i] = 0.0
    assert "often_shut_in" not in run_oil(volumes).reasons


def test_many_zero_months_get_a_caution():
    volumes = decline(1000, 48)
    for i in (10, 15, 20, 25, 30):
        volumes[i] = 0.0
    forecast = run_oil(volumes)
    assert forecast.status == "caution"
    assert "5 of the 48 months" in forecast.reasons["often_shut_in"]


# --- missing months ---

def test_missing_months_are_not_treated_as_zero():
    # On a clean decline, the forecast must be the same with 5 months missing.
    volumes = decline(1000, 48)
    for i in (10, 15, 20, 25, 30):
        volumes[i] = np.nan
    forecast = run_oil(volumes)
    assert list(forecast.reasons) == ["missing_months"]
    assert "5 of the 48 months" in forecast.reasons["missing_months"]
    assert forecast.volumes == pytest.approx(decline(1000, 72)[48:], rel=1e-3)


def test_4_missing_months_in_48_are_ok():
    volumes = decline(1000, 48)
    for i in (10, 15, 20, 25):
        volumes[i] = np.nan
    assert run_oil(volumes).status == "ok"


def test_missing_latest_months_do_not_shift_the_forecast():
    forecast = run_oil(decline(1000, 46) + [np.nan] * 2)
    assert list(forecast.reasons) == ["not_reported_lately"]
    assert "October 2023" in forecast.reasons["not_reported_lately"]
    assert forecast.volumes == pytest.approx(decline(1000, 72)[48:], rel=1e-3)


def test_lease_with_no_rows_for_12_months_has_no_forecast():
    df = make_lease(decline(1000, 36), [0.0] * 36)   # stops reporting after Dec 2022
    result = forecast_lease(df, month(47), B_BOUNDS, TERMINAL_DECLINE)
    assert result.status == "no_forecast"
    assert "after December 2022" in result.reasons[0]


# --- curves that don't suit the lease ---

def test_erratic_production_gets_a_caution():
    forecast = run_oil([1000, 200] * 24)
    assert forecast.status == "caution"
    assert "poor_fit" in forecast.reasons


def test_poor_fit_starts_at_35_percent_error():
    # Going up and down by a share of 1000 gives an error of about that share.
    assert "poor_fit" not in run_oil([1320, 680] * 24).reasons
    assert "poor_fit" in run_oil([1380, 620] * 24).reasons


def test_forecast_far_from_recent_production_gets_a_caution():
    # Production falls to a tenth 6 months before the cut-off.
    forecast = run_oil(decline(1000, 42, 0.99) + [60.0] * 6)
    assert forecast.status == "caution"
    assert "well below" in forecast.reasons["off_recent_production"]


def test_recent_production_above_the_curve_says_so():
    forecast = run_oil(decline(1000, 42, 0.9) + [150.0] * 6)
    assert "well above" in forecast.reasons["off_recent_production"]


def test_steep_steady_decline_is_not_off_recent_production():
    assert run_oil(decline(1000, 48, 0.75)).status == "ok"


def test_level_production_declines_at_the_terminal_decline():
    forecast = run_oil([1000] * 48)
    assert forecast.status == "ok"
    ratios = forecast.volumes[1:] / forecast.volumes[:-1]
    # A little slower than the terminal decline, because the recent months are above the curve.
    assert (ratios < 1).all()
    assert ratios[-1] == pytest.approx(np.exp(-TERMINAL_DECLINE), abs=0.004)


def test_failed_fit_passes_on_the_reason():
    volumes = decline(1000, 48)
    volumes[40] = -5.0
    forecast = run_oil(volumes)
    assert forecast.status == "no_forecast"
    assert "Some volumes are negative." in forecast.reasons["fit_failed"]


# --- the curve and the move back to it ---

def fitted(volumes: list[float]) -> tuple[pd.Series, ArpsFit]:
    """A series from Jan 2020 and the curve fitted to it."""
    fit_volumes = pd.Series(volumes, index=[month(i) for i in range(len(volumes))], dtype=float)
    return fit_volumes, fit_curve(fit_volumes, B_BOUNDS, TERMINAL_DECLINE)


@pytest.mark.parametrize("rate", [1.01, 1.0, np.exp(-0.005)])
def test_curve_never_declines_slower_than_the_terminal_decline(rate):
    fit_volumes, fit = fitted(decline(1000, 48, rate))
    assert fit.ok
    assert fit.di == TERMINAL_DECLINE
    # The level is the one that fits best: a bit higher or lower is worse.
    t = np.arange(48)
    errors = [((k * fit.rate(t) - fit_volumes) ** 2).sum() for k in (0.99, 1, 1.01)]
    assert min(errors) == errors[1]
    expected = fit_quality(fit_volumes, fit.rate(t))
    assert astuple(fit.quality) == pytest.approx(astuple(expected), nan_ok=True)


def test_curve_at_the_terminal_decline_leaves_out_missing_months():
    volumes = [1000.0] * 48
    volumes[10] = volumes[47] = np.nan
    fit_volumes, fit = fitted(volumes)
    t = np.delete(np.arange(48), [10, 47])
    shape = np.exp(-TERMINAL_DECLINE * t)
    assert fit.qi == pytest.approx(1000 * shape.sum() / (shape**2).sum())
    assert fit.n_months == 46


def test_faster_decline_keeps_the_hyperbolic_fit():
    fit_volumes, fit = fitted(decline(1000, 48))
    assert fit == fit_hyperbolic(np.arange(48), fit_volumes, B_BOUNDS, TERMINAL_DECLINE)


def test_forecast_starts_at_recent_production_and_moves_back_to_the_curve():
    # The last 6 months are at half the level of the curve.
    fit_volumes, fit = fitted(decline(1000, 48))
    fit_volumes.iloc[-6:] *= 0.5
    ratio = forecast_volumes(fit_volumes, fit, 120) / fit.rate(np.arange(48, 168))
    assert ratio[0] == pytest.approx(0.5, rel=1e-3)
    assert ratio[GAP_HALF_LIFE] == pytest.approx(0.5 ** 0.5, rel=1e-3)
    assert ratio[2 * GAP_HALF_LIFE] == pytest.approx(0.5 ** 0.25, rel=1e-3)
    assert ratio[-1] == pytest.approx(1, abs=0.01)


def test_missing_recent_months_are_left_out_of_the_level():
    fit_volumes, fit = fitted(decline(1000, 48))
    fit_volumes.iloc[-6:] *= 0.5
    fit_volumes.iloc[-2:] = np.nan
    ratio = forecast_volumes(fit_volumes, fit, 1) / fit.rate(np.array([48]))
    assert ratio[0] == pytest.approx(0.5, rel=1e-3)


def test_no_recent_production_leaves_the_curve_as_it_is():
    fit_volumes, fit = fitted(decline(1000, 48))
    fit_volumes.iloc[-6:] = 0.0
    assert forecast_volumes(fit_volumes, fit, 24) == pytest.approx(fit.rate(np.arange(48, 72)))


# --- the agreed settings ---

def test_agreed_settings_are_the_defaults():
    lease = make_lease(decline(1000, 48), [0.0] * 48)
    default = forecast_lease(lease, month(47)).monthly["oil_bbl"]
    chosen = forecast_lease(lease, month(47), (0.5, 2.0), monthly_nominal_decline(0.07)).monthly["oil_bbl"]
    assert len(default) == FORECAST_MONTHS
    assert default.equals(chosen)
    # In the last years, production falls 7% a year.
    assert default.iloc[-1] / default.iloc[-13] == pytest.approx(0.93, abs=1e-3)


def test_command_line_forecasts_one_lease(tmp_path, capsys):
    path = tmp_path / "production.parquet"
    make_lease(decline(1000, 48), [0.0] * 48).assign(is_complete=True).to_parquet(path)
    main(["08-00001-O", "--input", str(path), "--months", "24"])
    output = capsys.readouterr().out
    assert "08-00001-O: ok" in output
    assert "2024-01-01" in output   # the first forecast month
    with pytest.raises(SystemExit, match="08-99999-O is not in"):
        main(["08-99999-O", "--input", str(path)])


# --- the whole lease ---

def test_lease_takes_the_worse_status():
    result = run_lease(decline(1000, 48), [0.0] * 45 + [10.0] * 3)
    assert list(result.summary["status"]) == ["ok", "no_forecast"]
    assert result.status == "no_forecast"


def test_lease_with_no_production_gives_one_reason():
    result = run_lease([0.0] * 48, [0.0] * 48)
    assert result.status == "no_forecast"
    assert result.reasons == ["This lease has no reported oil or gas production."]


def test_wrong_input_raises():
    df = make_lease(decline(1000, 48), [0.0] * 48)
    two_leases = pd.concat([df, df.assign(lease_key="08-00002-O")])
    with pytest.raises(ValueError, match="Expected one lease, got 2"):
        forecast_lease(two_leases, month(47), B_BOUNDS, TERMINAL_DECLINE)
    with pytest.raises(ValueError, match="Expected one lease, got 0"):
        forecast_lease(df.iloc[0:0], month(47), B_BOUNDS, TERMINAL_DECLINE)
    with pytest.raises(ValueError, match="months must be"):
        forecast_lease(df, month(47), B_BOUNDS, TERMINAL_DECLINE, months=0)
    with pytest.raises(ValueError, match="terminal_decline is needed"):
        forecast_lease(df, month(47), B_BOUNDS, None)


def test_valuation_engine_refuses_a_missing_forecast():
    monthly = run_lease(decline(1000, 48), [0.0] * 48).monthly
    assert (calculate_monthly_royalty(monthly["oil_bbl"], monthly["gas_mcf"], 70, 3, 0.2) > 0).all()
    monthly = run_lease(decline(1000, 5), [0.0] * 5).monthly
    with pytest.raises(ValueError, match="finite"):
        calculate_monthly_royalty(monthly["oil_bbl"], monthly["gas_mcf"], 70, 3, 0.2)


# --- the District 08 sample ---

def test_sample_every_lease_has_a_forecast_or_a_reason():
    production = pd.read_parquet(SAMPLE_PRODUCTION)
    cut_off = cut_off_from_flags(production)
    statuses = set()
    for _, rows in production.groupby("lease_key"):
        result = forecast_lease(rows, cut_off, B_BOUNDS, TERMINAL_DECLINE)
        statuses.add(result.status)
        assert len(result.monthly) == FORECAST_MONTHS
        assert (result.reasons == []) == (result.status == "ok")
        for row in result.summary.itertuples():
            if row.status == "no_forecast":
                assert np.isnan(row.eur)
            else:
                assert row.eur >= row.produced_to_date
    assert statuses == {"ok", "caution", "no_forecast"}
