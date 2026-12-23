"""Tests for forecasting/arps_fits.py, on made-up leases and the sample leases.

The limits on b and the terminal decline below are test values, not recommendations.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forecasting import arps_fits, backtest
from forecasting.arps_fits import (
    arps_rate,
    fit_exponential,
    fit_hyperbolic,
    fit_quality,
    monthly_nominal_decline,
    months_since_start,
)

T = np.arange(60)
B_BOUNDS = (0, 2)
TERMINAL = 0.006


# --- The curves ---

def test_exponential_curve_falls_by_the_same_share_every_month():
    rate = arps_rate(T, qi=1000, di=0.05, b=0)
    assert rate[0] == 1000
    assert rate[1:] / rate[:-1] == pytest.approx(np.exp(-0.05))


def test_hyperbolic_and_harmonic_curves_match_the_formula():
    assert arps_rate(10, qi=1000, di=0.1, b=0.5) == pytest.approx(1000 / 1.5**2)
    assert arps_rate(10, qi=1000, di=0.1, b=1) == pytest.approx(500)


@pytest.mark.filterwarnings("error")
def test_tiny_b_gives_the_exponential_curve():
    exponential = arps_rate(T, 1000, 0.05, 0)
    for b in (1e-6, 1e-12, 1e-320):
        assert arps_rate(T, 1000, 0.05, b, TERMINAL) == pytest.approx(exponential, rel=1e-4)


def test_terminal_switch_is_smooth_and_then_exponential():
    qi, di, b = 1000, 0.1, 0.5
    switch = (di / TERMINAL - 1) / (b * di)  # the hyperbolic decline rate is TERMINAL here
    before = np.linspace(0, switch, 50)
    assert arps_rate(before, qi, di, b, TERMINAL) == pytest.approx(arps_rate(before, qi, di, b))
    after = switch + np.arange(100)
    rate = arps_rate(after, qi, di, b, TERMINAL)
    assert rate[1:] / rate[:-1] == pytest.approx(np.exp(-TERMINAL))
    assert rate[-1] < arps_rate(after[-1], qi, di, b)


def test_decline_already_below_the_terminal_stays_exponential():
    assert arps_rate(T, 1000, 0.004, 1.0, TERMINAL) == pytest.approx(arps_rate(T, 1000, 0.004, 0))


def test_annual_decline_converts_to_monthly():
    monthly = monthly_nominal_decline(0.08)
    assert np.exp(-12 * monthly) == pytest.approx(0.92)
    for bad in (-0.1, 1, 8):
        with pytest.raises(ValueError, match="annual decline"):
            monthly_nominal_decline(bad)


def test_missing_months_keep_their_place():
    dates = pd.to_datetime(["2023-11-01", "2023-12-01", "2024-03-01"])
    assert months_since_start(dates).tolist() == [0, 1, 4]
    assert months_since_start(pd.Series(dates)).tolist() == [0, 1, 4]


# --- Fits on made-up leases ---

def test_exponential_fit_finds_the_true_curve():
    fit = fit_exponential(T, arps_rate(T, 5000, 0.03, 0))
    assert fit.ok and fit.method == "exponential" and fit.b == 0 and fit.n_months == 60
    assert (fit.qi, fit.di) == pytest.approx((5000, 0.03), rel=1e-4)
    assert fit.quality.r_squared == pytest.approx(1)


@pytest.mark.parametrize("di, b, terminal", [
    (0.1, 0.5, None),
    (0.2, 1.0, None),
    (0.8, 1.9, None),
    (0.3, 1.3, TERMINAL),
    (0.3, 1.3, 0.05),  # the switch happens inside the fitted months
])
def test_hyperbolic_fit_finds_the_true_curve(di, b, terminal):
    fit = fit_hyperbolic(T, arps_rate(T, 5000, di, b, terminal), B_BOUNDS, terminal)
    assert fit.ok and fit.at_limit == ()
    assert (fit.qi, fit.di, fit.b) == pytest.approx((5000, di, b), rel=1e-3)


def test_fit_is_close_on_noisy_production():
    rng = np.random.default_rng(42)
    noisy = arps_rate(T, 5000, 0.1, 0.8) * rng.normal(1, 0.05, len(T))
    fit = fit_hyperbolic(T, noisy, B_BOUNDS)
    assert fit.qi == pytest.approx(5000, rel=0.1)
    assert fit.rate(T).sum() == pytest.approx(noisy.sum(), rel=0.02)


def test_fit_allows_for_missing_months():
    volume = arps_rate(T, 5000, 0.1, 0.8)
    missing = [5, 6, 7, 30]
    kept = np.delete(T, missing)
    blank = volume.copy()
    blank[missing] = np.nan
    for t, v in ((kept, volume[kept]), (T, blank)):
        fit = fit_hyperbolic(t, v, B_BOUNDS)
        assert (fit.di, fit.b) == pytest.approx((0.1, 0.8), rel=1e-3)
        assert fit.n_months == 56
        assert fit.quality.r_squared == pytest.approx(1)


def test_a_zero_month_counts_but_a_missing_month_does_not():
    volume = arps_rate(T, 5000, 0.05, 0)
    zero, missing = volume.copy(), volume.copy()
    zero[1], missing[1] = 0, np.nan
    assert fit_exponential(T, missing).qi == pytest.approx(5000, rel=1e-4)
    assert fit_exponential(T, zero).qi < 4900


def test_fit_does_not_depend_on_the_size_of_the_lease():
    volume = arps_rate(T, 1, 0.1, 0.8)
    small, large = (fit_hyperbolic(T, volume * size, B_BOUNDS) for size in (0.5, 5e6))
    assert (small.di, small.b) == pytest.approx((large.di, large.b), rel=1e-4)


def test_b_stays_inside_its_limits_and_is_reported():
    volume = arps_rate(T, 5000, 0.3, 1.8)
    fit = fit_hyperbolic(T, volume, (0.2, 1.0))
    assert fit.b == pytest.approx(1.0) and fit.at_limit == ("b",)
    fixed = fit_hyperbolic(T, volume, (1.0, 1.0))
    assert fixed.b == 1.0 and fixed.at_limit == ()


def test_rising_production_gives_a_flat_fit_that_is_reported():
    fit = fit_exponential(T, 100 + 10 * T)
    assert fit.ok and fit.di == pytest.approx(0, abs=1e-5) and fit.at_limit == ("di",)


def test_fitted_rate_uses_the_terminal_decline():
    fit = fit_hyperbolic(T, arps_rate(T, 5000, 0.3, 1.3, TERMINAL), B_BOUNDS, TERMINAL)
    late = fit.rate([400, 401])
    assert late[1] / late[0] == pytest.approx(np.exp(-TERMINAL))


# --- Fits that can't be made ---

@pytest.mark.parametrize("t, volume, reason", [
    ([0, 1], [10, 9], "Only 2 reported months"),
    ([], [], "Only 0 reported months"),
    (range(6), [9, 8] + [np.nan] * 4, "Only 2 reported months"),
    (range(6), [0] * 6, "No production"),
    (range(6), [9, 8, np.inf, 6, 5, 4], "not a number"),
    ([0, 1, np.nan, 3, 4, 5], [9, 8, 7, 6, 5, 4], "no date"),
    (range(6), [9, 8, -1, 6, 5, 4], "negative"),
    ([0, 1, 1, 2, 3, 4], [9, 8, 7, 6, 5, 4], "more than once"),
])
def test_unusable_data_returns_a_reason(t, volume, reason):
    for fit in (fit_exponential(t, volume), fit_hyperbolic(t, volume, B_BOUNDS, TERMINAL)):
        assert not fit.ok and reason in fit.reason
        assert fit.qi is fit.di is fit.b is fit.quality is None
        with pytest.raises(ValueError, match="no curve"):
            fit.rate(0)


def test_a_solver_that_does_not_converge_returns_a_reason(monkeypatch):
    volume = arps_rate(T, 5000, 0.1, 0.8)
    monkeypatch.setattr(arps_fits, "least_squares", lambda *a, **k: SimpleNamespace(success=False))
    assert "did not settle" in fit_hyperbolic(T, volume, B_BOUNDS).reason

    def crash(*args, **kwargs):
        raise np.linalg.LinAlgError("no solution")

    monkeypatch.setattr(arps_fits, "least_squares", crash)
    fit = fit_exponential(T, volume)
    assert not fit.ok and "no solution" in fit.reason


def test_wrong_settings_raise_an_error():
    volume = arps_rate(T, 5000, 0.1, 0.8)
    for bounds in ((1, 0.5), (-0.1, 1), (0, np.inf), (0, np.nan)):
        with pytest.raises(ValueError, match="b_bounds"):
            fit_hyperbolic(T, volume, bounds)
    for terminal in (0, -0.01, np.nan):
        with pytest.raises(ValueError, match="terminal decline"):
            fit_hyperbolic(T, volume, B_BOUNDS, terminal)
    with pytest.raises(ValueError, match="same length"):
        fit_exponential(T, volume[:-1])


# --- Fit quality ---

def test_fit_quality_by_hand():
    quality = fit_quality(actual=[100, 200, 300], predicted=[110, 190, 330])
    assert quality.r_squared == pytest.approx(1 - 1100 / 20000)
    assert quality.rmse == pytest.approx(np.sqrt(1100 / 3))
    assert quality.wape == pytest.approx(50 / 600)
    assert quality.bias == pytest.approx(30 / 600)


def test_fit_quality_with_nothing_to_compare_against():
    quality = fit_quality([0, 0], [1, 1])
    assert np.isnan([quality.r_squared, quality.wape, quality.bias]).all() and quality.rmse == 1
    with pytest.raises(ValueError, match="at least one month"):
        fit_quality([], [])


# --- Sample leases, over the months chosen by choose_fit_window ---

@pytest.fixture(scope="module")
def sample_windows():
    """The months to fit for every sample lease and stream that has a fit window."""
    df = pd.read_parquet("data/sample/production.parquet")
    df = df[df["is_complete"]]
    windows = {}
    for key, lease in df.groupby("lease_key"):
        start, end = lease["year_month"].min(), lease["year_month"].max()
        for stream, column in backtest.STREAMS.items():
            volumes = backtest.monthly_volumes(lease, column, start, end)
            window = backtest.choose_fit_window(volumes)
            if window is not None:
                windows[key, stream] = volumes[window.start:]
    return windows


def test_every_sample_window_gives_a_fit_or_a_reason(sample_windows):
    fitted = 0
    for volumes in sample_windows.values():
        t = months_since_start(volumes.index)
        exponential = fit_exponential(t, volumes)
        hyperbolic = fit_hyperbolic(t, volumes, B_BOUNDS, TERMINAL)
        if volumes.max() == 0:  # shut in for the whole window
            assert "No production" in exponential.reason and "No production" in hyperbolic.reason
            continue
        fitted += 1
        assert exponential.ok and hyperbolic.ok
        assert B_BOUNDS[0] <= hyperbolic.b <= B_BOUNDS[1]
        assert np.isfinite(hyperbolic.rate(np.arange(600))).all()
        # With b = 0 allowed, the exponential curve is one of the choices.
        assert hyperbolic.quality.rmse <= exponential.quality.rmse * (1 + 1e-6)
    assert fitted > 200


def test_fits_work_as_a_backtest_forecast():
    df = pd.read_parquet("data/sample/production.parquet")
    lease = df[df["lease_key"] == df["lease_key"].iloc[0]]

    def forecast(volumes, months):
        fit = fit_hyperbolic(months_since_start(volumes.index), volumes, B_BOUNDS, TERMINAL)
        return fit.rate(np.arange(len(volumes), len(volumes) + months))

    results, _ = backtest.run_backtest(lease, forecast=forecast)
    assert len(results) and np.isfinite(results["forecast"]).all()


def test_solver_does_not_get_stuck_on_a_worse_curve():
    # With a single starting point, this lease's full history got a worse fit than the exponential.
    df = pd.read_parquet("data/sample/production.parquet")
    lease = df[(df["lease_key"] == "08-36874-O") & df["is_complete"]]
    t = months_since_start(lease["year_month"])
    hyperbolic = fit_hyperbolic(t, lease["oil_bbl"], B_BOUNDS, TERMINAL)
    exponential = fit_exponential(t, lease["oil_bbl"])
    assert hyperbolic.quality.rmse <= exponential.quality.rmse * (1 + 1e-6)
