"""Fit-window choice and forecast backtest.

For each lease, the last 12 complete months are held out as test data and the
months before them are used for fitting. Oil and gas are scored separately,
since most leases produce mainly one or the other and the two can peak in
different months.

Rules used here:
- Peaks are found on a 3-month centered rolling mean, so a one-month spike
  doesn't count. A peak has to stand out by at least 20% of the maximum.
- The fit window starts at the last peak that reaches at least 50% of the
  maximum (usually a refrac or restart) and runs to the end of training,
  keeping at most the last 48 months. If that leaves fewer than 6 months,
  the overall peak is used instead.
- Forecast F is compared with actual A over the 12 test months:
  APE = |F - A| / A and bias = (F - A) / A. Results are the median APE
  (MdAPE) and the median and mean bias. Leases with A = 0 are counted but
  not scored.
- Months with no row in the production table count as zero.
- Leases and streams that can't be scored are logged with a reason:
  too_short (under 24 months of history), no_test_data (no rows in the test
  months), too_little_production (under 6 producing months), inactive (no
  production in the last 12 training months) or peak_too_recent (no fit
  window of 6 months).

The thresholds are the constants below. exponential_forecast() is a stand-in
until the Arps fit is ready; another forecast can be passed to run_backtest().

Usage from the command line (reads data/processed/production.parquet):
    python -m forecasting.backtest
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import signal

TEST_MONTHS = 12   # held-out months at the end of each lease
MIN_TRAIN_MONTHS = 24   # training months needed since first production
MIN_PRODUCING_MONTHS = 6   # non-zero training months needed for a stream to be scored
SMOOTHING_MONTHS = 3   # rolling mean used before looking for peaks
PEAK_PROMINENCE = 0.2   # how far a peak must stand out, as a share of the series maximum
PEAK_FRACTION = 0.5   # a peak this share of the maximum or more counts as significant
MIN_FIT_MONTHS = 6   # shortest fit window allowed
MAX_FIT_MONTHS = 48   # longest fit window allowed (the most recent months are kept)
INACTIVE_MONTHS = 12   # a stream with no production in this many final training months is inactive

STREAMS = {"oil": "oil_bbl", "gas": "gas_mcf"}

DEFAULT_INPUT_PATH = Path("data/processed/production.parquet")
DEFAULT_RESULTS_PATH = Path("data/processed/backtest_results.csv")
DEFAULT_SKIPS_PATH = Path("data/processed/backtest_skips.csv")

RESULT_COLUMNS = [
    "lease_key", "stream", "fit_start", "fit_months", "used_overall_peak", "forecast", "actual",
]
SKIP_COLUMNS = ["lease_key", "stream", "reason"]

# Takes the fit-window volumes (indexed by month) and the number of months to
# forecast; returns that many monthly volumes.
ForecastFn = Callable[[pd.Series, int], np.ndarray]


@dataclass
class FitWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    months: int
    used_overall_peak: bool   # True if the last significant peak left too short a window


def cut_off_from_flags(production: pd.DataFrame) -> pd.Timestamp:
    """The latest month flagged is_complete in the production table."""
    complete = production.loc[production["is_complete"], "year_month"]
    if complete.empty:
        raise ValueError("No month in the production table is flagged is_complete.")
    return pd.Timestamp(complete.max())


def holdout_start(cut_off: str | pd.Timestamp, test_months: int = TEST_MONTHS) -> pd.Timestamp:
    """First month of the test window that ends at the cut-off month."""
    return pd.Timestamp(cut_off) - pd.DateOffset(months=test_months - 1)


def split_train_test(
    production: pd.DataFrame,
    cut_off: str | pd.Timestamp,
    test_months: int = TEST_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split production rows into (train, test).
    test holds the `test_months` months ending at the cut-off; train holds
    every earlier month. Rows after the cut-off are dropped.
    """
    cut_off = pd.Timestamp(cut_off)
    start = holdout_start(cut_off, test_months)
    months = pd.to_datetime(production["year_month"])
    train = production[months < start]
    test = production[(months >= start) & (months <= cut_off)]
    return train, test


def month_number(months) -> np.ndarray:
    """Months since Jan 1970, so month arithmetic is plain integer arithmetic."""
    return np.asarray(months, dtype="datetime64[M]").astype(np.int64)


@lru_cache(maxsize=None)
def month_index(start: pd.Timestamp, n_months: int) -> pd.DatetimeIndex:
    """First-of-month dates from start, cached because most leases share a few start months."""
    return pd.date_range(start, periods=n_months, freq="MS")


def monthly_volumes(
    rows: pd.DataFrame, column: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    """One lease's volumes for every month from start to end, with missing months as 0."""
    first = month_number(start.to_datetime64())
    n_months = int(month_number(end.to_datetime64()) - first) + 1
    offsets = month_number(rows["year_month"].to_numpy()) - first
    values = rows[column].fillna(0.0).to_numpy(dtype=float)
    keep = (offsets >= 0) & (offsets < n_months)
    volumes = np.zeros(n_months)
    np.add.at(volumes, offsets[keep], values[keep])
    return pd.Series(volumes, index=month_index(start, n_months))


def smooth(volumes: pd.Series, smoothing_months: int = SMOOTHING_MONTHS) -> np.ndarray:
    """Centered rolling mean, so peaks stay in the month they happened."""
    return volumes.rolling(smoothing_months, center=True, min_periods=1).mean().to_numpy()


def find_peaks(
    volumes: pd.Series,
    smoothing_months: int = SMOOTHING_MONTHS,
    prominence: float = PEAK_PROMINENCE,
) -> list[int]:
    """Positions of the peaks in the smoothed volumes, in time order.

    A zero is put before the series so that a lease whose first month is its
    highest still has a peak there. The last month can't be a peak, since a
    series that is still rising hasn't peaked yet.
    """
    smoothed = smooth(volumes, smoothing_months)
    top = smoothed.max() if len(smoothed) else 0.0
    if top <= 0:
        return []
    padded = np.concatenate([[0.0], smoothed])
    peaks, _ = signal.find_peaks(padded, prominence=prominence * top)
    return [int(p) - 1 for p in peaks]


def choose_fit_window(
    volumes: pd.Series,
    peak_fraction: float = PEAK_FRACTION,
    min_fit_months: int = MIN_FIT_MONTHS,
    max_fit_months: int = MAX_FIT_MONTHS,
    smoothing_months: int = SMOOTHING_MONTHS,
) -> FitWindow | None:
    """The months to fit, from the last significant peak to the end of the series.

    `volumes` is one stream's training series, indexed by month. Falls back to
    the overall peak if the last significant peak leaves fewer than
    `min_fit_months` months, and returns None if the overall peak does too.
    Keeps at most the last `max_fit_months` months.
    """
    smoothed = smooth(volumes, smoothing_months)
    peaks = find_peaks(volumes, smoothing_months)
    significant = [p for p in peaks if smoothed[p] >= peak_fraction * smoothed.max()]
    n = len(volumes)

    if significant and n - significant[-1] >= min_fit_months:
        start, used_overall_peak = significant[-1], False
    else:
        start, used_overall_peak = int(np.argmax(smoothed)), True
        if n - start < min_fit_months:
            return None

    # The smoothed peak can sit a month off the real one; start at the highest
    # raw month within the smoothing window around it.
    half = smoothing_months // 2
    lo, hi = max(start - half, 0), min(start + half + 1, n - min_fit_months + 1)
    start = lo + int(np.argmax(volumes.to_numpy()[lo:hi]))
    start = max(start, n - max_fit_months)
    return FitWindow(
        start=volumes.index[start],
        end=volumes.index[-1],
        months=n - start,
        used_overall_peak=used_overall_peak,
    )


def exponential_forecast(fit_volumes: pd.Series, months: int = TEST_MONTHS) -> np.ndarray:
    """Stand-in forecast until the Arps fit is ready.

    Fits a straight line to log(volume) over the non-zero months of the fit
    window (an exponential decline) and extends it `months` months past the
    window. Growth is not extrapolated: a rising trend is held flat.
    """
    q = fit_volumes.to_numpy(dtype=float)
    t = np.arange(len(q))
    producing = q > 0
    if producing.sum() < 2:
        return np.full(months, q.mean())
    slope, intercept = np.polyfit(t[producing], np.log(q[producing]), 1)
    slope = min(slope, 0.0)
    future = np.arange(len(q), len(q) + months)
    return np.exp(intercept + slope * future)


def backtest_lease(
    lease_key: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    cut_off: pd.Timestamp,
    forecast: ForecastFn = exponential_forecast,
    test_months: int = TEST_MONTHS,
) -> tuple[list[dict], list[dict]]:
    """Backtest one lease. Returns (result rows, skip rows), one per stream at most."""
    if test.empty:
        return [], [{"lease_key": lease_key, "stream": "both", "reason": "no_test_data"}]

    test_start = holdout_start(cut_off, test_months)
    train_end = test_start - pd.DateOffset(months=1)
    producing = train[(train["oil_bbl"].fillna(0) > 0) | (train["gas_mcf"].fillna(0) > 0)]
    if producing.empty:
        return [], [{"lease_key": lease_key, "stream": "both", "reason": "too_short"}]
    first_month = pd.Timestamp(producing["year_month"].min())
    train_months = (train_end.year - first_month.year) * 12 + train_end.month - first_month.month + 1
    if train_months < MIN_TRAIN_MONTHS:
        return [], [{"lease_key": lease_key, "stream": "both", "reason": "too_short"}]

    results, skips = [], []
    for stream, column in STREAMS.items():
        history = monthly_volumes(train, column, first_month, train_end)
        if (history > 0).sum() < MIN_PRODUCING_MONTHS:
            skips.append({"lease_key": lease_key, "stream": stream, "reason": "too_little_production"})
            continue
        if (history.iloc[-INACTIVE_MONTHS:] <= 0).all():
            skips.append({"lease_key": lease_key, "stream": stream, "reason": "inactive"})
            continue
        window = choose_fit_window(history)
        if window is None:
            skips.append({"lease_key": lease_key, "stream": stream, "reason": "peak_too_recent"})
            continue
        predicted = forecast(history[window.start:], test_months)
        actual = monthly_volumes(test, column, test_start, cut_off)
        results.append({
            "lease_key": lease_key,
            "stream": stream,
            "fit_start": window.start,
            "fit_months": window.months,
            "used_overall_peak": window.used_overall_peak,
            "forecast": float(np.sum(predicted)),
            "actual": float(actual.sum()),
        })
    return results, skips


def run_backtest(
    production: pd.DataFrame,
    cut_off: str | pd.Timestamp | None = None,
    forecast: ForecastFn = exponential_forecast,
    test_months: int = TEST_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest every lease. Returns (results, skips).

    results has one row per scored lease and stream (RESULT_COLUMNS); skips
    has one row per skipped lease or stream with the reason (SKIP_COLUMNS).
    The cut-off defaults to the latest month flagged is_complete.
    """
    cut_off = cut_off_from_flags(production) if cut_off is None else pd.Timestamp(cut_off)
    train, test = split_train_test(production, cut_off, test_months)
    test_by_lease = dict(tuple(test.groupby("lease_key")))
    empty_test = test.iloc[0:0]

    results, skips = [], []
    for lease_key, lease_train in train.groupby("lease_key"):
        lease_test = test_by_lease.get(lease_key, empty_test)
        lease_results, lease_skips = backtest_lease(
            lease_key, lease_train, lease_test, cut_off, forecast, test_months
        )
        results.extend(lease_results)
        skips.extend(lease_skips)

    # Leases that only appear in the test window have no training data
    for lease_key in sorted(set(test_by_lease) - set(train["lease_key"])):
        skips.append({"lease_key": lease_key, "stream": "both", "reason": "too_short"})

    return pd.DataFrame(results, columns=RESULT_COLUMNS), pd.DataFrame(skips, columns=SKIP_COLUMNS)


def score(results: pd.DataFrame) -> pd.DataFrame:
    """MdAPE and bias on 12-month cumulative production, one row per stream.

    Rows with actual = 0 are left out (APE is undefined) and counted in
    skipped_zero_actual. Oil and gas are never combined.
    """
    rows = []
    for stream in STREAMS:
        stream_results = results[results["stream"] == stream]
        zero_actual = stream_results["actual"] <= 0
        scored = stream_results[~zero_actual]
        error = (scored["forecast"] - scored["actual"]) / scored["actual"]
        rows.append({
            "stream": stream,
            "leases_scored": len(scored),
            "skipped_zero_actual": int(zero_actual.sum()),
            "mdape": error.abs().median() if len(scored) else np.nan,
            "median_bias": error.median() if len(scored) else np.nan,
            "mean_bias": error.mean() if len(scored) else np.nan,
        })
    return pd.DataFrame(rows).set_index("stream")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest forecasts on the last 12 complete months.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="production table (Parquet)")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--skips", type=Path, default=DEFAULT_SKIPS_PATH)
    parser.add_argument(
        "--cut-off", default=None, help="YYYY-MM (default: latest month flagged is_complete)"
    )
    args = parser.parse_args(argv)

    production = pd.read_parquet(args.input)
    cut_off = cut_off_from_flags(production) if args.cut_off is None else pd.Timestamp(args.cut_off)
    results, skips = run_backtest(production, cut_off)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results, index=False)
    skips.to_csv(args.skips, index=False)

    start = holdout_start(cut_off)
    print(f"Test window: {start:%Y-%m} to {cut_off:%Y-%m}. Leases: {production['lease_key'].nunique()}.")
    print("\nSkipped (lease and stream):")
    print(skips.groupby(["stream", "reason"]).size().to_string() if len(skips) else "none")
    print("\nScores on 12-month cumulative production:")
    print(score(results).to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nWrote {args.results} and {args.skips}.")


if __name__ == "__main__":
    main()
