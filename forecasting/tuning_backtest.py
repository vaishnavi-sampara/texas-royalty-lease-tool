"""Before and after scores for the forecast tuning, and a check on the cautions.

Before is the hyperbolic method as it was compared in compare_methods.py: the
fit window starts at the last peak of at least OLD_PEAK_FRACTION of the
maximum, and the forecast is the fitted curve. After is the final forecast in
lease_forecast.py, with every rule it uses now. Both use the agreed settings in
defaults.py and forecast the same held-out months.

Rules used here:
- Only streams that have both forecasts are scored, so before and after are
  always compared on the same leases.
- The scores are the ones in backtest.py: MdAPE and bias on cumulative
  production over the test window. Two shares are added: forecasts that are more
  than 50% off (big_miss), and forecasts of more than double the actual
  (over_double).
- The caution table shows how often the forecast was more than 50% off with each
  caution and with none. A caution is useful if its share is clearly higher than
  the share for "none". Streams with several cautions are in several rows. A
  shut-in stream has a forecast of zero, so it is counted on its own.

The rules were chosen with earlier cut-offs (--cut-off 2025-07 and before), which
keeps the latest 12 months for the final scores.

Usage from the command line (reads data/processed/production.parquet):
    python -m forecasting.tuning_backtest
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.backtest import (
    DEFAULT_INPUT_PATH,
    STREAMS,
    TEST_MONTHS,
    cut_off_from_flags,
    holdout_start,
    monthly_volumes,
    run_backtest,
    split_train_test,
)
from forecasting.compare_methods import LEASE_TYPES, N_CHUNKS, arps_hyperbolic_forecast
from forecasting.defaults import B_BOUNDS, TERMINAL_DECLINE
from forecasting.lease_forecast import STATUSES, forecast_stream

OLD_PEAK_FRACTION = 0.5   # the peak rule before the tuning
BIG_MISS = 0.5   # error above which a forecast counts as a big miss
VERSIONS = ["before", "after"]

DEFAULT_OUTPUT_DIR = Path("data/processed/forecast_tuning")

FORECAST_COLUMNS = [
    "lease_key", "stream", "status", "reasons", "months_reported", "before", "after", "actual",
]


def old_forecast(fit_volumes: pd.Series, months: int) -> np.ndarray:
    """The hyperbolic forecast before the tuning."""
    return arps_hyperbolic_forecast(fit_volumes, months, B_BOUNDS, TERMINAL_DECLINE)


def forecast_both(
    production: pd.DataFrame, cut_off: pd.Timestamp, test_months: int
) -> pd.DataFrame:
    """One row per lease and stream with production before the test window (FORECAST_COLUMNS).

    `before` is NaN for streams that the backtest skips, such as leases with
    under 24 months of history. `reasons` holds the short names of the cautions.
    """
    train, test = split_train_test(production, cut_off, test_months)
    test_by_lease = dict(tuple(test.groupby("lease_key")))
    train_end = holdout_start(cut_off, test_months) - pd.DateOffset(months=1)

    rows = []
    for lease_key, lease_train in train.groupby("lease_key"):
        producing = lease_train[(lease_train[list(STREAMS.values())].fillna(0) > 0).any(axis=1)]
        if producing.empty:
            continue
        lease_test = test_by_lease.get(lease_key, test.iloc[0:0])
        for stream, column in STREAMS.items():
            history = monthly_volumes(lease_train, column, producing["year_month"].min(), train_end)
            forecast = forecast_stream(history, stream, months=test_months)
            rows.append({
                "lease_key": lease_key,
                "stream": stream,
                "status": forecast.status,
                "reasons": " ".join(forecast.reasons),
                "months_reported": lease_test["year_month"].nunique(),
                "after": float(forecast.volumes.sum()),
                "actual": float(lease_test[column].sum()),
            })
    after = pd.DataFrame(rows, columns=[c for c in FORECAST_COLUMNS if c != "before"])
    before, _ = run_backtest(production, cut_off, old_forecast, test_months, OLD_PEAK_FRACTION)
    before = before.rename(columns={"forecast": "before"})[["lease_key", "stream", "before"]]
    return after.merge(before, on=["lease_key", "stream"], how="left")[FORECAST_COLUMNS]


def compare_tuning(
    production: pd.DataFrame,
    cut_off: str | pd.Timestamp | None = None,
    test_months: int = TEST_MONTHS,
    workers: int = 1,
) -> pd.DataFrame:
    """forecast_both for the whole table. With more workers the answer is the same, only quicker."""
    cut_off = cut_off_from_flags(production) if cut_off is None else pd.Timestamp(cut_off)
    if workers == 1:
        parts = [forecast_both(production, cut_off, test_months)]
    else:
        lease_number = production.groupby("lease_key").ngroup()
        chunks = [rows for _, rows in production.groupby(lease_number % N_CHUNKS)]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(forecast_both, rows, cut_off, test_months) for rows in chunks]
            parts = [job.result() for job in jobs]
    return pd.concat(parts, ignore_index=True).sort_values(["lease_key", "stream"], ignore_index=True)


def percentage_error(forecasts: pd.DataFrame, version: str) -> pd.Series:
    """(forecast - actual) / actual."""
    return (forecasts[version] - forecasts["actual"]) / forecasts["actual"]


def score_tuning(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Scores before and after, for all leases and by lease type. Oil and gas stay separate."""
    scored = forecasts[forecasts[VERSIONS].notna().all(axis=1) & (forecasts["actual"] > 0)]
    lease_type = scored["lease_key"].str[-1].map(LEASE_TYPES)
    groups = {"all": scored, **dict(tuple(scored.groupby(lease_type)))}
    rows = []
    for name, group in groups.items():
        for stream in STREAMS:
            stream_rows = group[group["stream"] == stream]
            if stream_rows.empty:
                continue
            for version in VERSIONS:
                error = percentage_error(stream_rows, version)
                rows.append({
                    "group": name,
                    "stream": stream,
                    "leases": len(stream_rows),
                    "version": version,
                    "mdape": error.abs().median(),
                    "median_bias": error.median(),
                    "big_miss": (error.abs() > BIG_MISS).mean(),
                    "over_double": (error > 1).mean(),
                })
    return pd.DataFrame(rows)


def caution_table(forecasts: pd.DataFrame, test_months: int = TEST_MONTHS) -> pd.DataFrame:
    """How accurate the final forecast was for each caution, and with none."""
    fitted = forecasts[
        forecasts["after"].notna()
        & (forecasts["reasons"] != "shut_in")
        & (forecasts["actual"] > 0)
        & (forecasts["months_reported"] == test_months)
    ]
    reasons = fitted["reasons"].str.split()
    names = sorted({name for names in reasons for name in names})
    groups = {"none": fitted[reasons.str.len() == 0], "any": fitted[reasons.str.len() > 0]}
    groups.update({name: fitted[[name in found for found in reasons]] for name in names})
    rows = []
    for name, group in groups.items():
        error = percentage_error(group, "after")
        rows.append({
            "caution": name,
            "streams": len(group),
            "mdape": error.abs().median(),
            "median_bias": error.median(),
            "big_miss": (error.abs() > BIG_MISS).mean(),
        })
    return pd.DataFrame(rows)


def status_shares(forecasts: pd.DataFrame) -> pd.Series:
    """Share of leases with each status. A lease takes the worse of its two streams."""
    worst = forecasts["status"].map(STATUSES.index).groupby(forecasts["lease_key"]).max()
    return worst.map(dict(enumerate(STATUSES))).value_counts(normalize=True).reindex(STATUSES, fill_value=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the forecast before and after the tuning.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="production table (Parquet)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cut-off", default=None, help="YYYY-MM (default: latest month flagged is_complete)"
    )
    parser.add_argument(
        "--test-months", type=int, default=TEST_MONTHS, help="months held out (default: 12)"
    )
    parser.add_argument("--workers", type=int, default=4, help="processes to run at once")
    args = parser.parse_args(argv)

    production = pd.read_parquet(args.input)
    cut_off = cut_off_from_flags(production) if args.cut_off is None else pd.Timestamp(args.cut_off)
    forecasts = compare_tuning(production, cut_off, args.test_months, args.workers)
    scores = score_tuning(forecasts)
    cautions = caution_table(forecasts, args.test_months)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output_dir / "forecasts.csv", index=False)
    scores.to_csv(args.output_dir / "scores.csv", index=False)
    cautions.to_csv(args.output_dir / "cautions.csv", index=False)

    def show(table):
        return table.to_string(index=False, float_format=lambda x: f"{x:.3f}")

    print(f"Test window: {holdout_start(cut_off, args.test_months):%Y-%m} to {cut_off:%Y-%m}.")
    print(f"\nScores on {args.test_months}-month cumulative production:\n{show(scores)}")
    print(f"\nHow often the final forecast was over {BIG_MISS:.0%} off, by caution:\n{show(cautions)}")
    print(f"\nShare of leases by status:\n{status_shares(forecasts).round(3).to_string()}")
    print(f"\nWrote the tables to {args.output_dir}.")


if __name__ == "__main__":
    main()
