"""Unit tests for forecasting/compare_methods.py.

The b limits and terminal decline here are test values, not recommendations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.arps_fits import arps_rate, monthly_nominal_decline
from forecasting.compare_methods import (
    B_RESULTS,
    METHODS,
    WINDOW_GROUPS,
    all_scores,
    arps_exponential_forecast,
    arps_hyperbolic_forecast,
    b_table,
    compare_methods,
    difference_range,
    flat_forecast,
    main,
    percentage_errors,
    score_table,
    scored_by_both,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PRODUCTION = ROOT / "data" / "sample" / "production.parquet"

B_BOUNDS = (0, 1.5)
TERMINAL_DECLINE = monthly_nominal_decline(0.07)


def month(i: int) -> pd.Timestamp:
    """Month number i counted from Jan 2020 (0 = 2020-01-01)."""
    return pd.Timestamp(2020 + i // 12, i % 12 + 1, 1)


def series(values: list[float]) -> pd.Series:
    """Monthly volumes starting in Jan 2020."""
    return pd.Series(values, index=pd.date_range(month(0), periods=len(values), freq="MS"), dtype=float)


def curve(b: float, months: int, di: float = 0.1) -> list[float]:
    """An Arps curve that starts at 1000."""
    return list(arps_rate(np.arange(months), 1000, di, b, TERMINAL_DECLINE))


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


def make_forecasts(rows: list[tuple]) -> pd.DataFrame:
    """Forecast table from (lease_key, stream, actual, exponential, hyperbolic). Flat is 100."""
    df = pd.DataFrame(rows, columns=["lease_key", "stream", "actual", *METHODS])
    df["flat"] = 100.0
    df["lease_type"] = df["lease_key"].str[-1].map({"O": "oil lease", "G": "gas lease"})
    return df


# --- the two methods ---

def test_exponential_forecast_continues_an_exponential_decline():
    volumes = curve(b=0, months=48)
    forecast = arps_exponential_forecast(series(volumes[:36]), 12)
    assert forecast == pytest.approx(volumes[36:], rel=1e-4)


def test_hyperbolic_forecast_continues_a_hyperbolic_decline():
    volumes = curve(b=1.0, months=48)
    forecast = arps_hyperbolic_forecast(series(volumes[:36]), 12, B_BOUNDS, TERMINAL_DECLINE)
    assert forecast == pytest.approx(volumes[36:], rel=1e-3)


def test_missing_month_does_not_shift_the_forecast():
    volumes = curve(b=1.0, months=48)
    fit_volumes = series(volumes[:36])
    fit_volumes.iloc[[5, 6, 20]] = np.nan
    forecast = arps_hyperbolic_forecast(fit_volumes, 12, B_BOUNDS, TERMINAL_DECLINE)
    assert forecast == pytest.approx(volumes[36:], rel=1e-3)


def test_b_bounds_limit_the_curve():
    # With b held near 0, the forecast has to match the exponential method. A higher
    # lower limit makes the decline slow down more, so the forecast is higher.
    fit_volumes = series(curve(b=1.0, months=36))
    low_b = arps_hyperbolic_forecast(fit_volumes, 12, (0, 1e-6), 1e-6)
    assert low_b == pytest.approx(arps_exponential_forecast(fit_volumes, 12), rel=1e-3)
    high_b = arps_hyperbolic_forecast(fit_volumes, 12, (1.5, 2), 1e-6)
    assert (high_b > arps_hyperbolic_forecast(fit_volumes, 12, (0, 2), 1e-6)).all()


def test_flat_forecast_repeats_the_last_12_months():
    volumes = series([900] * 10 + [100] * 6 + [200] * 6)
    volumes.iloc[-1] = np.nan   # left out of the average
    assert flat_forecast(volumes, 3) == pytest.approx([(6 * 100 + 5 * 200) / 11] * 3)


def test_failed_fit_gives_nan_not_an_error():
    too_few = series([100, 90])
    assert np.isnan(arps_exponential_forecast(too_few, 12)).all()
    assert np.isnan(arps_hyperbolic_forecast(too_few, 12, B_BOUNDS, TERMINAL_DECLINE)).all()


# --- the comparison ---

def test_each_method_wins_on_its_own_curve():
    df = make_production({
        "08-00001-O": (curve(b=1.2, months=60), [0.0] * 60),
        "08-00002-G": ([0.0] * 60, curve(b=0, months=60, di=0.03)),
    })
    forecasts, skips = compare_methods(df, cut_off=month(59))
    errors = percentage_errors(forecasts).abs()
    assert list(forecasts["lease_key"]) == ["08-00001-O", "08-00002-G"]
    assert list(forecasts["lease_type"]) == ["oil lease", "gas lease"]
    assert errors.loc[0, "hyperbolic"] < 0.01
    assert errors.loc[0, "exponential"] > 0.1
    assert errors.loc[1, "exponential"] < 0.01
    assert forecasts.loc[0, "flat"] == pytest.approx(sum(curve(b=1.2, months=60)[36:48]))
    assert len(skips) == 2   # the stream each lease doesn't produce


def test_longer_test_window():
    oil = curve(b=1.0, months=84)
    df = make_production({"08-00001-O": (oil, [0.0] * 84)})
    forecasts, _ = compare_methods(df, cut_off=month(83), test_months=36)
    assert forecasts.loc[0, "actual"] == pytest.approx(sum(oil[48:]))
    assert forecasts.loc[0, "hyperbolic"] == pytest.approx(sum(oil[48:]), rel=0.01)


def test_fit_window_groups():
    df = make_production({
        "08-00001-O": ([300.0] * 25 + curve(b=0, months=23), [0.0] * 48),   # 11 months to fit
        "08-00002-O": (curve(b=0, months=48), [0.0] * 48),                  # 36 months to fit
    })
    long_lease = make_production({"08-00003-O": (curve(b=0, months=70, di=0.02), [0.0] * 70)})
    long_lease["year_month"] = long_lease["year_month"] - pd.DateOffset(months=22)
    forecasts, _ = compare_methods(pd.concat([df, long_lease]), cut_off=month(47))
    assert list(forecasts["fit_months"]) == [11, 36, 48]
    assert list(forecasts["fit_window"]) == [WINDOW_GROUPS[i] for i in (0, 1, 2)]


def test_fit_window_group_edges():
    # The peak comes 23, 24, 47 and 48 months before the end of training.
    leases = {}
    for i, months_to_fit in enumerate([23, 24, 47, 48]):
        oil = [300.0] * (60 - months_to_fit) + curve(b=0, months=months_to_fit + 12, di=0.02)
        leases[f"08-{i:05d}-O"] = (oil, [0.0] * 72)
    forecasts, _ = compare_methods(make_production(leases), cut_off=month(71))
    assert list(forecasts["fit_months"]) == [23, 24, 47, 48]
    assert list(forecasts["fit_window"]) == [WINDOW_GROUPS[i] for i in (0, 1, 1, 2)]


def test_streams_that_cannot_be_compared_are_left_out():
    forecasts = make_forecasts([
        ("a-O", "oil", 100.0, 110.0, 120.0),
        ("b-O", "oil", 0.0, 5.0, 5.0),         # no production to compare with
        ("c-O", "oil", 100.0, 90.0, np.nan),   # the hyperbolic fit failed
    ])
    assert list(scored_by_both(forecasts)["lease_key"]) == ["a-O"]


def test_score_table_by_hand():
    forecasts = make_forecasts([
        ("a-O", "oil", 100.0, 80.0, 110.0),   # -20% and +10%
        ("b-O", "oil", 100.0, 60.0, 95.0),    # -40% and -5%
        ("c-G", "oil", 100.0, 70.0, 130.0),   # -30% and +30%
    ])
    row = score_table(forecasts).iloc[0]
    assert row["leases"] == 3
    assert row["exponential_mdape"] == pytest.approx(0.3)
    assert row["hyperbolic_mdape"] == pytest.approx(0.1)
    assert row["exponential_bias"] == pytest.approx(-0.3)
    assert row["hyperbolic_bias"] == pytest.approx(0.1)
    assert row["flat_mdape"] == 0
    assert row["difference"] == pytest.approx(-0.2)

    by_type = score_table(forecasts, "lease_type").set_index("group")
    assert by_type.loc["oil lease", "leases"] == 2
    assert by_type.loc["oil lease", "hyperbolic_mdape"] == pytest.approx(0.075)
    assert by_type.loc["gas lease", "hyperbolic_mdape"] == pytest.approx(0.3)


def test_difference_range_is_zero_when_the_methods_agree():
    errors = pd.DataFrame({"exponential": [0.1, -0.2, 0.3], "hyperbolic": [-0.1, 0.2, 0.3]})
    assert difference_range(errors) == (0.0, 0.0)


def test_difference_range_is_below_zero_when_hyperbolic_is_always_closer():
    exponential = np.linspace(0.2, 0.6, 200)
    errors = pd.DataFrame({"exponential": exponential, "hyperbolic": exponential - 0.15})
    low, high = difference_range(errors)
    assert low == pytest.approx(-0.15)
    assert high == pytest.approx(-0.15)


def test_difference_range_covers_95_percent():
    # For normal errors, the median of n leases has a standard error of about 1.25 / sqrt(n).
    rng = np.random.default_rng(0)
    n = 4000
    errors = pd.DataFrame({"exponential": np.full(n, 5.0), "hyperbolic": rng.normal(3, 1, n)})
    low, high = difference_range(errors)
    assert high - low == pytest.approx(2 * 1.96 * 1.25 / np.sqrt(n), rel=0.15)


# --- where b ends up ---

def test_b_result_is_reported_for_the_right_lease():
    n = 60
    df = make_production({
        "08-00001-O": (curve(b=0, months=n), [0.0] * n),              # exponential
        "08-00002-O": (curve(b=1.0, months=n), [0.0] * n),
        "08-00003-O": (curve(b=3.0, months=n, di=0.5), [0.0] * n),    # above the top limit
        "08-00004-O": (curve(b=0, months=n, di=0.003), [0.0] * n),    # below the terminal decline
    })
    forecasts, _ = compare_methods(df, cut_off=month(n - 1), b_bounds=B_BOUNDS)
    assert list(forecasts["b_result"]) == [
        "at the bottom limit", "between the limits", "at the top limit", "no effect",
    ]
    assert forecasts.loc[1, "b"] == pytest.approx(1.0, abs=0.01)
    assert forecasts.loc[2, "b"] == pytest.approx(1.5)


def test_b_table_by_hand():
    forecasts = make_forecasts([
        ("a-O", "oil", 100.0, 80.0, 110.0),
        ("b-O", "oil", 100.0, 60.0, 90.0),
        ("c-O", "oil", 100.0, 70.0, 70.0),
        ("d-O", "oil", 100.0, 50.0, 50.0),
    ])
    forecasts["b_result"] = ["at the top limit", "at the top limit", "at the bottom limit", "no effect"]
    table = b_table(forecasts).set_index("b_result")
    assert list(table.index) == ["at the bottom limit", "at the top limit", "no effect"]
    assert table.loc["at the top limit", "share"] == 0.5
    assert table.loc["at the top limit", "exponential_mdape"] == pytest.approx(0.3)
    assert table.loc["at the top limit", "hyperbolic_mdape"] == pytest.approx(0.1)
    assert table.loc["at the top limit", "hyperbolic_bias"] == pytest.approx(0)


# --- the District 08 sample ---

def test_sample_compares_at_least_100_leases():
    production = pd.read_parquet(SAMPLE_PRODUCTION)
    forecasts, skips = compare_methods(production)

    assert scored_by_both(forecasts)["lease_key"].nunique() >= 100
    assert set(forecasts["lease_key"]) | set(skips["lease_key"]) == set(production["lease_key"])
    assert set(forecasts["b_result"].dropna()) <= set(B_RESULTS)
    assert b_table(forecasts).groupby("stream")["share"].sum().to_list() == pytest.approx([1, 1])

    scores = all_scores(forecasts)
    overall = scores[scores["split_by"] == "none"].set_index("stream")["leases"]
    for split_by in ["lease_type", "fit_window"]:
        split = scores[scores["split_by"] == split_by].groupby("stream")["leases"].sum()
        assert split.to_dict() == overall.to_dict()


def test_main_writes_the_tables_and_charts(tmp_path: Path, capsys):
    df = make_production({
        f"08-{i:05d}-O": (curve(b=0.5, months=48), curve(b=1.0, months=48)) for i in range(5)
    })
    production = tmp_path / "production.parquet"
    df.to_parquet(production, index=False)
    output = tmp_path / "comparison"

    # Two workers, so the test also covers splitting the leases between processes.
    main(["--input", str(production), "--output-dir", str(output),
          "--cut-off", "2023-12", "--workers", "2"])

    assert sorted(path.name for path in output.iterdir()) == [
        "b_results.csv", "bias_by_group.png", "error_by_group.png", "error_spread.png",
        "forecasts.csv", "scores.csv", "skips.csv",
    ]
    assert len(pd.read_csv(output / "forecasts.csv")) == 10   # 5 leases, oil and gas
    assert "Test window: 2023-01 to 2023-12" in capsys.readouterr().out
