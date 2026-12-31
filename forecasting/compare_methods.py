"""Compare the exponential and hyperbolic Arps methods on the backtest.

Both methods are fitted to the same months of the same leases and forecast the
same held-out months, using run_backtest (forecasting/backtest.py) and the fits
in forecasting/arps_fits.py. The output is a table of forecasts, a table of
scores, a table of where b ended up and three charts.

Rules used here:
- The hyperbolic method is the modified hyperbolic curve: b is kept between
  B_MIN and B_MAX, and the decline never slows below the terminal decline.
- Only streams that both methods could fit are compared, so the two are always
  scored on the same leases. Streams that either method could not fit are
  counted.
- A flat forecast (the average of the last 12 months of the fit window,
  repeated) is scored alongside as a yardstick. It isn't a candidate, because a
  forecast that never declines can't be used to value a lease.
- The scores are the ones in backtest.py: MdAPE and bias on cumulative
  production over the test window. Oil and gas are scored separately.
- Lease type is the RRC lease type, oil (O) or gas (G). The scores are also
  split by the length of the fit window, since a short window means the lease
  peaked or restarted recently.
- difference is hyperbolic MdAPE minus exponential MdAPE, so below zero means
  that hyperbolic is more accurate. difference_low and difference_high are a
  95% bootstrap range. If it includes zero, the data can't separate the two.
- Where b ended up comes from at_limit on each hyperbolic fit: at the bottom
  limit, between the limits or at the top limit. If the decline is already at
  or below the terminal decline, b has no effect on the curve, so those fits
  are counted on their own.

The limits on b were chosen with an earlier cut-off (--cut-off 2025-07), which
keeps the latest 12 months for the final scores. The terminal decline mostly
acts after the test window, so the backtest can't choose it; it is an assumption.

The comparison was made before the tuning (forecasting/tuning_backtest.py), when a
peak had to reach 50% of the maximum to start the fit window. It is now 70%, so a new
run gives slightly different scores.

Usage from the command line (reads data/processed/production.parquet):
    python -m forecasting.compare_methods
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecasting.arps_fits import (
    ArpsFit,
    fit_exponential,
    fit_hyperbolic,
    monthly_nominal_decline,
    months_since_start,
)
from forecasting.backtest import (
    DEFAULT_INPUT_PATH,
    STREAMS,
    TEST_MONTHS,
    cut_off_from_flags,
    holdout_start,
    run_backtest,
    score,
)
from forecasting.defaults import ANNUAL_TERMINAL_DECLINE, B_MAX, B_MIN

METHODS = ["exponential", "hyperbolic"]
FORECASTS = [*METHODS, "flat"]   # flat is only a yardstick
FLAT_MONTHS = 12   # months averaged for the flat forecast
LEASE_TYPES = {"O": "oil lease", "G": "gas lease"}   # last letter of the lease key
WINDOW_GROUPS = ["under 24 months", "24 to 47 months", "48 months"]
B_RESULTS = ["at the bottom limit", "between the limits", "at the top limit", "no effect"]
GROUP_LABELS = {
    "all": "All leases",
    "oil lease": "Oil leases",
    "gas lease": "Gas leases",
    "under 24 months": "Under 24 months to fit",
    "24 to 47 months": "24 to 47 months to fit",
    "48 months": "48 months to fit",
}

N_CHUNKS = 40   # the leases are split into this many parts, shared between the workers
N_BOOTSTRAP = 1000   # redraws used for the 95% range
SEED = 42   # makes the redraws the same every time

DEFAULT_OUTPUT_DIR = Path("data/processed/method_comparison")

COLORS = {"exponential": "#257de0", "hyperbolic": "#f47230", "flat": "#a8a8a8"}
LABELS = {"exponential": "Exponential", "hyperbolic": "Hyperbolic", "flat": "Flat (yardstick)"}
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"


def months_ahead(fit: ArpsFit, fit_length: int, months: int) -> np.ndarray:
    """The curve for the months after the fit window, or NaN if there is no curve."""
    if not fit.ok:
        return np.full(months, np.nan)
    return fit.rate(np.arange(fit_length, fit_length + months))


def arps_exponential_forecast(fit_volumes: pd.Series, months: int = TEST_MONTHS) -> np.ndarray:
    """Forecast from the exponential Arps fit."""
    fit = fit_exponential(months_since_start(fit_volumes.index), fit_volumes)
    return months_ahead(fit, len(fit_volumes), months)


def arps_hyperbolic_forecast(
    fit_volumes: pd.Series,
    months: int,
    b_bounds: tuple[float, float],
    terminal_decline: float,
    fits: list[ArpsFit] | None = None,
) -> np.ndarray:
    """Forecast from the modified hyperbolic Arps fit. The terminal decline is nominal and monthly.

    If a list is passed as `fits`, the fit is added to it, so that b can be
    looked at afterwards.
    """
    t = months_since_start(fit_volumes.index)
    fit = fit_hyperbolic(t, fit_volumes, b_bounds, terminal_decline)
    if fits is not None:
        fits.append(fit)
    return months_ahead(fit, len(fit_volumes), months)


def where_b_ended(fit: ArpsFit, b_bounds: tuple[float, float]) -> str | None:
    """One of B_RESULTS, or None if there is no curve."""
    if not fit.ok:
        return None
    if fit.di <= fit.terminal_decline:
        return "no effect"
    if "b" not in fit.at_limit:
        return "between the limits"
    return "at the bottom limit" if fit.b < sum(b_bounds) / 2 else "at the top limit"


def flat_forecast(fit_volumes: pd.Series, months: int = TEST_MONTHS) -> np.ndarray:
    """The average of the last 12 months of the fit window, repeated."""
    return np.full(months, fit_volumes.iloc[-FLAT_MONTHS:].mean())


def forecast_all(
    production: pd.DataFrame,
    cut_off: pd.Timestamp,
    b_bounds: tuple[float, float],
    terminal_decline: float,
    test_months: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest every method. Returns (forecasts, skips), with one forecast column per method."""
    fits = []

    def hyperbolic_forecast(fit_volumes, months):
        return arps_hyperbolic_forecast(fit_volumes, months, b_bounds, terminal_decline, fits)

    # The skips don't depend on the forecast, so they are the same every time.
    forecasts, skips = run_backtest(production, cut_off, arps_exponential_forecast, test_months)
    hyperbolic, _ = run_backtest(production, cut_off, hyperbolic_forecast, test_months)
    flat, _ = run_backtest(production, cut_off, flat_forecast, test_months)

    # run_backtest goes through the leases in the same order every time and adds one
    # result per forecast, so the rows and the fits line up.
    forecasts = forecasts.rename(columns={"forecast": "exponential"})
    forecasts["hyperbolic"] = hyperbolic["forecast"]
    forecasts["flat"] = flat["forecast"]
    forecasts["b"] = [fit.b for fit in fits]
    forecasts["b_result"] = [where_b_ended(fit, b_bounds) for fit in fits]
    return forecasts, skips


def compare_methods(
    production: pd.DataFrame,
    cut_off: str | pd.Timestamp | None = None,
    b_bounds: tuple[float, float] = (B_MIN, B_MAX),
    annual_terminal_decline: float = ANNUAL_TERMINAL_DECLINE,
    test_months: int = TEST_MONTHS,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest the methods on every lease. Returns (forecasts, skips).

    With more than one worker, the leases are shared between that many
    processes. The answer is the same, only quicker.
    """
    cut_off = cut_off_from_flags(production) if cut_off is None else pd.Timestamp(cut_off)
    settings = (cut_off, b_bounds, monthly_nominal_decline(annual_terminal_decline), test_months)
    if workers == 1:
        parts = [forecast_all(production, *settings)]
    else:
        lease_number = production.groupby("lease_key").ngroup()
        chunks = [rows for _, rows in production.groupby(lease_number % N_CHUNKS)]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(forecast_all, rows, *settings) for rows in chunks]
            parts = [job.result() for job in jobs]

    forecasts = pd.concat([part[0] for part in parts], ignore_index=True)
    skips = pd.concat([part[1] for part in parts], ignore_index=True)
    forecasts["lease_type"] = forecasts["lease_key"].str[-1].map(LEASE_TYPES)
    forecasts["fit_window"] = pd.cut(
        forecasts["fit_months"].astype(int), [0, 23, 47, np.inf], labels=WINDOW_GROUPS
    )
    order = ["lease_key", "stream"]
    return (
        forecasts.sort_values(order, ignore_index=True),
        skips.sort_values(order, ignore_index=True),
    )


def scored_by_both(forecasts: pd.DataFrame) -> pd.DataFrame:
    """The rows that can be compared: both methods have a forecast and actual is above zero."""
    return forecasts[forecasts[METHODS].notna().all(axis=1) & (forecasts["actual"] > 0)]


def percentage_errors(forecasts: pd.DataFrame) -> pd.DataFrame:
    """(forecast - actual) / actual, one column per method."""
    return forecasts[FORECASTS].sub(forecasts["actual"], axis=0).div(forecasts["actual"], axis=0)


def difference_range(errors: pd.DataFrame) -> tuple[float, float]:
    """95% bootstrap range for hyperbolic MdAPE minus exponential MdAPE.

    Whole leases are redrawn, so each draw compares the methods on the same leases.
    """
    sizes = errors[METHODS].abs().to_numpy()
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(N_BOOTSTRAP):
        exponential, hyperbolic = np.median(sizes[rng.integers(0, len(sizes), len(sizes))], axis=0)
        differences.append(hyperbolic - exponential)
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def score_table(forecasts: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Scores for each method side by side, one row per stream and group.

    `group` is a column to split by, such as "lease_type". Without it, there is
    one row per stream.
    """
    scored = scored_by_both(forecasts)
    groups = {"all": scored} if group is None else dict(tuple(scored.groupby(group, observed=True)))
    rows = []
    for name, group_rows in groups.items():
        scores = {
            method: score(group_rows.rename(columns={method: "forecast"})) for method in FORECASTS
        }
        for stream in STREAMS:
            stream_rows = group_rows[group_rows["stream"] == stream]
            if stream_rows.empty:
                continue
            errors = percentage_errors(stream_rows)
            low, high = difference_range(errors)
            row = {
                "split_by": group or "none",
                "group": name,
                "stream": stream,
                "leases": len(stream_rows),
            }
            for method in FORECASTS:
                row[f"{method}_mdape"] = scores[method].loc[stream, "mdape"]
                row[f"{method}_bias"] = scores[method].loc[stream, "median_bias"]
            row["difference"] = row["hyperbolic_mdape"] - row["exponential_mdape"]
            row["difference_low"] = low
            row["difference_high"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def all_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Scores overall, by lease type and by fit window, in one table."""
    splits = [None, "lease_type", "fit_window"]
    return pd.concat([score_table(forecasts, group) for group in splits], ignore_index=True)


def b_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Where b ended up in the hyperbolic fits, and how accurate each case was."""
    scored = scored_by_both(forecasts)
    rows = []
    for stream in STREAMS:
        stream_rows = scored[scored["stream"] == stream]
        for b_result in B_RESULTS:
            group = stream_rows[stream_rows["b_result"] == b_result]
            if group.empty:
                continue
            errors = percentage_errors(group)
            rows.append({
                "stream": stream,
                "b_result": b_result,
                "leases": len(group),
                "share": len(group) / len(stream_rows),
                "exponential_mdape": errors["exponential"].abs().median(),
                "hyperbolic_mdape": errors["hyperbolic"].abs().median(),
                "hyperbolic_bias": errors["hyperbolic"].median(),
            })
    return pd.DataFrame(rows)


def style_axis(ax: plt.Axes, grid_axis: str) -> None:
    """Light gridlines and no box around the chart."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED_COLOR, length=0)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_scores(scores: pd.DataFrame, measure: str, title: str, path: Path) -> None:
    """Bars for each method. `measure` is "mdape" or "bias"."""
    labels = [
        f"{GROUP_LABELS[row.group]}: {row.stream}\n({row.leases:,})"
        for row in scores.itertuples()
    ]
    y = np.arange(len(scores))[::-1]
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.8 * len(scores)))
    for method, offset in zip(FORECASTS, [0.27, 0, -0.27]):
        values = 100 * scores[f"{method}_{measure}"]
        bars = ax.barh(y + offset, values, height=0.24, color=COLORS[method], label=LABELS[method])
        text = "%.1f%%" if measure == "mdape" else "%+.1f%%"
        ax.bar_label(bars, fmt=text, padding=4, color=TEXT_COLOR, fontsize=9)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_yticks(y, labels)
    ax.margins(x=0.12, y=0.01)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    style_axis(ax, "x")
    fig.suptitle(title, x=0.02, ha="left", color=TEXT_COLOR, fontsize=13)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_spread(forecasts: pd.DataFrame, path: Path) -> None:
    """Share of leases whose error is within each size, for each method."""
    scored = scored_by_both(forecasts)
    limits = np.arange(0, 101)
    fig, axes = plt.subplots(1, len(STREAMS), figsize=(10, 4.6), sharey=True)
    for ax, stream in zip(axes, STREAMS):
        errors = 100 * percentage_errors(scored[scored["stream"] == stream]).abs()
        for method in FORECASTS:
            share = [100 * (errors[method] <= limit).mean() for limit in limits]
            ax.plot(limits, share, color=COLORS[method], linewidth=2, label=LABELS[method])
        ax.set_title(f"{stream.capitalize()} ({len(errors):,} leases)", loc="left", fontsize=11)
        ax.set_xlabel("Error on production in the test window, at most", color=MUTED_COLOR)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.yaxis.set_major_formatter("{x:.0f}%")
        style_axis(ax, "both")
    axes[0].set_ylabel("Share of leases", color=MUTED_COLOR)
    fig.suptitle("How many leases are forecast within a given error", x=0.02, ha="left", fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the exponential and hyperbolic methods.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="production table (Parquet)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cut-off", default=None, help="YYYY-MM (default: latest month flagged is_complete)"
    )
    parser.add_argument("--b-min", type=float, default=B_MIN, help="lower limit on b")
    parser.add_argument("--b-max", type=float, default=B_MAX, help="upper limit on b")
    parser.add_argument(
        "--terminal-decline", type=float, default=ANNUAL_TERMINAL_DECLINE,
        help="annual, as a fraction (0.07 = 7%%)",
    )
    parser.add_argument(
        "--test-months", type=int, default=TEST_MONTHS, help="months held out (default: 12)"
    )
    parser.add_argument("--workers", type=int, default=4, help="processes to run at once")
    args = parser.parse_args(argv)

    plt.switch_backend("Agg")   # draws to files, so no window is needed
    production = pd.read_parquet(args.input)
    cut_off = cut_off_from_flags(production) if args.cut_off is None else pd.Timestamp(args.cut_off)
    b_bounds = (args.b_min, args.b_max)
    forecasts, skips = compare_methods(
        production, cut_off, b_bounds, args.terminal_decline, args.test_months, args.workers
    )
    scores = all_scores(forecasts)
    b_results = b_table(forecasts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output_dir / "forecasts.csv", index=False)
    skips.to_csv(args.output_dir / "skips.csv", index=False)
    scores.to_csv(args.output_dir / "scores.csv", index=False)
    b_results.to_csv(args.output_dir / "b_results.csv", index=False)
    plot_scores(
        scores, "mdape", f"Median error on {args.test_months}-month production (lower is better)",
        args.output_dir / "error_by_group.png",
    )
    plot_scores(
        scores, "bias", f"Median bias on {args.test_months}-month production (below zero = too low)",
        args.output_dir / "bias_by_group.png",
    )
    plot_error_spread(forecasts, args.output_dir / "error_spread.png")

    start = holdout_start(cut_off, args.test_months)
    not_fitted = forecasts[METHODS].isna().any(axis=1).sum()
    zero_actual = (forecasts["actual"] <= 0).sum()
    print(f"Test window: {start:%Y-%m} to {cut_off:%Y-%m}. Leases: {production['lease_key'].nunique()}.")
    print(f"b from {args.b_min:g} to {args.b_max:g}, terminal decline {args.terminal_decline:.1%} a year.")
    print(f"Leases compared: {scored_by_both(forecasts)['lease_key'].nunique()}.")
    print(f"Streams left out: {zero_actual} with no production in the test window, {not_fitted} not fitted.")
    print("\nSkipped by the backtest (lease and stream):")
    print(skips.groupby(["stream", "reason"]).size().to_string() if len(skips) else "none")
    print(f"\nScores on {args.test_months}-month cumulative production:")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWhere b ended up, with b from {args.b_min:g} to {args.b_max:g}:")
    print(b_results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWrote the tables and charts to {args.output_dir}.")


if __name__ == "__main__":
    main()
