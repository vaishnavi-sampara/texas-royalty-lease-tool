"""Unit tests for forecasting/backtest.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.backtest import (
    MAX_FIT_MONTHS,
    MIN_TRAIN_MONTHS,
    TEST_MONTHS,
    choose_fit_window,
    exponential_forecast,
    find_peaks,
    holdout_start,
    main,
    run_backtest,
    score,
    split_train_test,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRODUCTION = ROOT / "data" / "sample" / "production.parquet"


def month(i: int) -> pd.Timestamp:
    """Month number i counted from Jan 2020 (0 = 2020-01-01)."""
    return pd.Timestamp(2020 + i // 12, i % 12 + 1, 1)


def series(values: list[float]) -> pd.Series:
    """Monthly volumes starting in Jan 2020."""
    return pd.Series(values, index=pd.date_range(month(0), periods=len(values), freq="MS"), dtype=float)


def decline(start: float, months: int, rate: float = 0.95) -> list[float]:
    """start, start * rate, start * rate**2, ... for `months` months."""
    return [start * rate ** k for k in range(months)]


def make_production(leases: dict[str, tuple[list[float], list[float]]]) -> pd.DataFrame:
    """Production table in the data-contract format: {lease_key: (oil, gas)}, both from Jan 2020."""
    rows = []
    for lease_key, (oil, gas) in leases.items():
        for i, (o, g) in enumerate(zip(oil, gas)):
            rows.append({
                "lease_key": lease_key,
                "district": "08",
                "oil_gas_code": lease_key[-1],
                "year_month": month(i),
                "oil_bbl": float(o),
                "gas_mcf": float(g),
                "is_complete": True,
            })
    return pd.DataFrame(rows)


# --- train/test split ---

def test_split_holds_out_exactly_12_months_before_the_cut_off():
    df = make_production({"08-00001-O": ([100.0] * 48, [0.0] * 48)})
    train, test = split_train_test(df, cut_off=month(40))
    assert sorted(test["year_month"].unique()) == [month(i) for i in range(29, 41)]
    assert train["year_month"].max() == month(28)
    assert len(train) + len(test) == 41   # months after the cut-off are dropped


def test_holdout_start_is_11_months_before_cut_off():
    assert holdout_start("2026-07") == pd.Timestamp("2025-08-01")
    assert TEST_MONTHS == 12


def test_test_months_never_reach_the_forecast():
    # Test months have huge volumes; the forecast must only ever see training months.
    oil = decline(1000, 36) + [1e9] * 12
    df = make_production({"08-00001-O": (oil, oil)})
    seen = []

    def recording_forecast(fit_volumes: pd.Series, months: int) -> np.ndarray:
        seen.append(fit_volumes)
        return np.zeros(months)

    results, _ = run_backtest(df, cut_off=month(47), forecast=recording_forecast)
    assert len(seen) == 2   # oil and gas
    for fit_volumes in seen:
        assert fit_volumes.index.max() == month(35)
        assert fit_volumes.max() < 1e9
    assert (results["actual"] == 12e9).all()


def test_cut_off_defaults_to_latest_complete_month():
    oil = decline(1000, 40) + [0.0] * 3
    df = make_production({"08-00001-O": (oil, [0.0] * 43)})
    df["is_complete"] = df["year_month"] <= month(39)
    results, _ = run_backtest(df)
    oil_row = results[results["stream"] == "oil"].iloc[0]
    assert oil_row["actual"] == pytest.approx(sum(oil[28:40]))


# --- peaks and fit window ---

def test_one_clean_peak():
    volumes = series([200, 500, 800] + decline(1000, 36))
    assert len(find_peaks(volumes)) == 1
    window = choose_fit_window(volumes)
    assert window.start == month(3)
    assert window.end == month(38)
    assert window.months == 36
    assert not window.used_overall_peak


def test_lease_that_starts_at_its_peak():
    volumes = series(decline(1000, 30))
    assert choose_fit_window(volumes).start == month(0)


def test_later_significant_peak_is_chosen():
    # Peak of 1000 in month 2, decline to about 300, then a refrac back up to 800 in month 30.
    first = [400, 700] + decline(1000, 25)
    refrac = [500, 650, 800] + decline(800, 15, 0.93)[1:]
    volumes = series(first + refrac)
    assert len(find_peaks(volumes)) == 2
    window = choose_fit_window(volumes)
    assert window.start == month(29)
    assert not window.used_overall_peak


def test_later_peak_has_to_reach_70_percent_of_the_maximum():
    first = [400, 700] + decline(1000, 25)
    volumes = series(first + [500, 600] + decline(650, 15, 0.93))
    assert len(find_peaks(volumes)) == 2
    assert choose_fit_window(volumes).start == month(2)
    assert choose_fit_window(volumes, peak_fraction=0.5).start == month(29)


def test_run_backtest_can_use_another_peak_rule():
    oil = [400, 700] + decline(1000, 25) + [500, 600] + decline(650, 27, 0.93)
    df = make_production({"08-00001-O": (oil, [0.0] * len(oil))})
    starts = [run_backtest(df, peak_fraction=f)[0]["fit_start"].iloc[0] for f in (0.5, 0.7)]
    assert starts == [month(29), month(2)]
    assert run_backtest(df)[0]["fit_start"].iloc[0] == month(2)


def test_later_peak_below_half_the_maximum_is_not_significant():
    first = [400, 700] + decline(1000, 25, 0.9)
    small_restart = [150, 300, 400] + decline(400, 15, 0.85)[1:]
    volumes = series(first + small_restart)
    assert len(find_peaks(volumes)) == 2
    assert choose_fit_window(volumes).start == month(2)


def test_one_month_spike_is_ignored():
    tail = decline(1000, 40)
    tail[30] = 600   # about 4x the months around it
    volumes = series([300, 600] + tail)
    assert choose_fit_window(volumes).start == month(2)


def test_falls_back_to_overall_peak_when_last_peak_is_too_recent():
    # A second significant peak 3 months before the end of training leaves too short a window.
    volumes = series([500] + decline(1000, 30, 0.9) + [600, 900, 700, 500, 400])
    window = choose_fit_window(volumes)
    assert window.start == month(1)
    assert window.used_overall_peak


def test_long_window_keeps_only_the_last_48_months():
    volumes = series([500] + decline(1000, 80, 0.98))
    window = choose_fit_window(volumes)
    assert window.months == MAX_FIT_MONTHS
    assert window.start == month(81 - MAX_FIT_MONTHS)
    assert window.end == month(80)


def test_still_rising_has_no_fit_window():
    volumes = series([100 * k for k in range(1, 30)])
    assert find_peaks(volumes) == []
    assert choose_fit_window(volumes) is None

# --- missing months in training ---

def test_gap_does_not_create_a_peak():
    # Filled with zeros, months 10-14 would make a second peak at month 15.
    volumes = series(decline(1000, 36))
    volumes.iloc[10:15] = np.nan
    assert find_peaks(volumes) == [0]
    window = choose_fit_window(volumes)
    assert window.start == month(0)
    assert window.months == 31   # 36 months less the 5 missing ones


def test_window_needs_6_reported_months():
    volumes = series([100, 400, 700] + decline(1000, 8))
    assert choose_fit_window(volumes).start == month(3)
    volumes.iloc[[5, 6, 7]] = np.nan   # leaves 5 reported months from the peak
    assert choose_fit_window(volumes) is None


def test_gap_in_training_does_not_change_the_forecast():
    # On a clean decline, dropping rows must give the same forecast as the full history.
    oil = decline(1000, 48)
    full = make_production({"08-00001-O": (oil, [0.0] * 48)})
    gap = full[~full["year_month"].isin([month(20), month(21), month(35)])]
    for df in (full, gap):
        results, _ = run_backtest(df, cut_off=month(47))
        assert results.iloc[0]["forecast"] == pytest.approx(sum(oil[36:]))

# --- skipping ---

def test_short_lease_is_skipped():
    n = MIN_TRAIN_MONTHS - 1 + TEST_MONTHS
    df = make_production({"08-00001-O": (decline(1000, n), [0.0] * n)})
    results, skips = run_backtest(df, cut_off=month(n - 1))
    assert results.empty
    assert skips.to_dict("records") == [{"lease_key": "08-00001-O", "stream": "both", "reason": "too_short"}]


def test_lease_with_no_test_rows_is_skipped():
    df = make_production({
        "08-00001-O": (decline(1000, 48), [0.0] * 48),
        "08-00002-O": (decline(1000, 30), [0.0] * 30),   # stops reporting before the test window
    })
    results, skips = run_backtest(df, cut_off=month(47))
    assert list(results["lease_key"]) == ["08-00001-O"]
    assert {"lease_key": "08-00002-O", "stream": "both", "reason": "no_test_data"} in skips.to_dict("records")


def test_lease_with_a_missing_test_month_is_skipped():
    df = make_production({"08-00001-O": (decline(1000, 48), [0.0] * 48)})
    df = df[df["year_month"] != month(40)]
    results, skips = run_backtest(df, cut_off=month(47))
    assert results.empty
    assert skips.to_dict("records") == [
        {"lease_key": "08-00001-O", "stream": "both", "reason": "missing_test_months"}
    ]


def test_reported_zero_in_the_test_window_is_still_scored():
    oil = decline(1000, 48)
    oil[40] = 0.0
    df = make_production({"08-00001-O": (oil, [0.0] * 48)})
    results, _ = run_backtest(df, cut_off=month(47))
    assert results.iloc[0]["actual"] == pytest.approx(sum(oil[36:]))


def test_oil_only_lease_skips_gas():
    df = make_production({"08-00001-O": (decline(1000, 48), [0.0] * 48)})
    results, skips = run_backtest(df, cut_off=month(47))
    assert list(results["stream"]) == ["oil"]
    assert skips.to_dict("records") == [
        {"lease_key": "08-00001-O", "stream": "gas", "reason": "too_little_production"}
    ]


def test_stream_with_no_recent_production_is_skipped_as_inactive():
    # Oil stops 15 months before the end of training and stays at zero; gas keeps going.
    oil = decline(1000, 21) + [0.0] * 27
    gas = decline(5000, 48)
    df = make_production({"08-00001-O": (oil, gas)})
    results, skips = run_backtest(df, cut_off=month(47))
    assert list(results["stream"]) == ["gas"]
    assert skips.to_dict("records") == [{"lease_key": "08-00001-O", "stream": "oil", "reason": "inactive"}]


def test_oil_and_gas_get_their_own_fit_windows():
    oil = [400, 700] + decline(1000, 46)
    gas = [100] * 15 + [300, 600] + decline(900, 31)   # gas peaks 15 months after oil
    df = make_production({"08-00001-O": (oil, gas)})
    results, skips = run_backtest(df, cut_off=month(47))
    fit_start = results.set_index("stream")["fit_start"]
    assert fit_start["oil"] == month(2)
    assert fit_start["gas"] == month(17)
    assert skips.empty


# --- forecast and scoring ---

def test_exponential_forecast_continues_the_decline():
    fit = series(decline(1000, 12, 0.9))
    forecast = exponential_forecast(fit, 3)
    assert forecast == pytest.approx([1000 * 0.9 ** k for k in (12, 13, 14)])


def test_exponential_forecast_does_not_extrapolate_growth():
    fit = series([100, 110, 120, 130, 140, 150])
    forecast = exponential_forecast(fit, 12)
    assert np.allclose(forecast, forecast[0])


def test_score_by_hand():
    results = pd.DataFrame([
        {"lease_key": "a", "stream": "oil", "forecast": 110.0, "actual": 100.0},   # +10%
        {"lease_key": "b", "stream": "oil", "forecast": 80.0, "actual": 100.0},    # -20%
        {"lease_key": "c", "stream": "oil", "forecast": 150.0, "actual": 100.0},   # +50%
        {"lease_key": "d", "stream": "oil", "forecast": 5.0, "actual": 0.0},       # can't be scored
        {"lease_key": "a", "stream": "gas", "forecast": 90.0, "actual": 200.0},    # -55%
    ])
    scores = score(results)

    assert scores.loc["oil", "leases_scored"] == 3
    assert scores.loc["oil", "skipped_zero_actual"] == 1
    assert scores.loc["oil", "mdape"] == pytest.approx(0.2)
    assert scores.loc["oil", "median_bias"] == pytest.approx(0.1)
    assert scores.loc["oil", "mean_bias"] == pytest.approx(0.4 / 3)

    assert scores.loc["gas", "leases_scored"] == 1
    assert scores.loc["gas", "skipped_zero_actual"] == 0
    assert scores.loc["gas", "mdape"] == pytest.approx(0.55)
    assert scores.loc["gas", "median_bias"] == pytest.approx(-0.55)


def test_score_with_no_results_for_a_stream():
    results = pd.DataFrame([{"lease_key": "a", "stream": "oil", "forecast": 1.0, "actual": 0.0}])
    scores = score(results)
    assert scores.loc["oil", "leases_scored"] == 0
    assert scores.loc["oil", "skipped_zero_actual"] == 1
    assert np.isnan(scores.loc["gas", "mdape"])


def test_main_writes_results_and_skips(tmp_path: Path, capsys):
    df = make_production({
        "08-00001-O": (decline(1000, 48), [0.0] * 48),
        "08-00002-G": ([0.0] * 48, decline(5000, 48)),
    })
    production = tmp_path / "production.parquet"
    df.to_parquet(production, index=False)
    results_path, skips_path = tmp_path / "results.csv", tmp_path / "skips.csv"

    main(["--input", str(production), "--results", str(results_path),
          "--skips", str(skips_path), "--cut-off", "2023-12"])

    results = pd.read_csv(results_path)
    assert sorted(zip(results["lease_key"], results["stream"])) == [
        ("08-00001-O", "oil"), ("08-00002-G", "gas"),
    ]
    assert len(pd.read_csv(skips_path)) == 2
    assert "Test window: 2023-01 to 2023-12" in capsys.readouterr().out


# --- the District 08 sample ---

@pytest.fixture(scope="module")
def sample_backtest() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    production = pd.read_parquet(SAMPLE_PRODUCTION)
    results, skips = run_backtest(production)
    return production, results, skips


def test_sample_every_lease_and_stream_is_scored_or_skipped(sample_backtest):
    production, results, skips = sample_backtest
    accounted = set(results["lease_key"]) | set(skips["lease_key"])
    assert accounted == set(production["lease_key"])
    for lease_key, lease_skips in skips.groupby("lease_key"):
        if "both" in set(lease_skips["stream"]):
            assert lease_key not in set(results["lease_key"])
            assert len(lease_skips) == 1
    assert not results.duplicated(["lease_key", "stream"]).any()


def test_sample_fit_windows_stop_before_the_test_window(sample_backtest):
    # The sample's latest complete month is 2026-07, so training ends 2025-07.
    _, results, _ = sample_backtest
    fit_start = pd.to_datetime(results["fit_start"])
    assert fit_start.max() <= pd.Timestamp("2025-02-01")   # at least MIN_FIT_MONTHS before 2025-07
    assert results["fit_months"].between(6, MAX_FIT_MONTHS).all()


def test_sample_scores_are_sensible(sample_backtest):
    _, results, _ = sample_backtest
    scores = score(results)
    assert (scores["leases_scored"] >= 50).all()
    assert scores["mdape"].between(0, 1).all()
    assert (results["forecast"] >= 0).all()
