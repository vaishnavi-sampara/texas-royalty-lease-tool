"""Monthly forecast and EUR for one lease, with reasons when it can't be trusted.

Oil and gas are forecast separately. The months to fit come from
choose_fit_window (forecasting/backtest.py) and the curve from fit_hyperbolic
(forecasting/arps_fits.py). The forecast starts the month after the cut-off.

Each stream gets a status, and the lease takes the worse of the two:
- ok: nothing to warn about
- caution: there is a forecast, but the reasons say why it may be wrong
- no_forecast: not enough to go on. Volumes are NaN, not zero, so the lease
  can't be valued at nothing by mistake.

Rules used here:
- Short history: under 6 producing months there is no forecast. Under 24
  months since first production there is one, with a caution. The same goes for
  a fit window with under 12 reported months, such as after a recent restart.
- Peak too recent: if there is no fit window with 6 reported months, there is
  no forecast.
- Shut-in: a stream with no production in the last 12 months has a forecast of
  zero, with a caution. If the lease has no rows for those months, there is no
  forecast.
- Zero months are real zeros and stay in the fit. The stream gets a caution if
  they are 10% or more of the fit window, or if the latest month is zero.
- Months with no row in the production table are unknown, not zero, and are
  left out of the fit. The stream gets a caution if they are 10% or more of
  the fit window, or if the latest month is missing.
- Poor fit: a caution if the total error is over 30% of production (WAPE).
- Off recent production: a caution if the curve is more than 50% above or below
  what was reported over the last 6 months.
- Not declining: a caution if the decline is slower than the terminal decline.
- A stream that never produced has a forecast of zero and status ok, since most
  leases produce mainly one or the other.

EUR (estimated ultimate recovery) is production to date plus the forecast. The
production table starts in January 2015, so anything produced before that is
not counted. There is no economic limit: volumes run to the last forecast month.

The thresholds are the constants below. The limits on b and the terminal decline
have to be passed in, since they haven't been chosen yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting.arps_fits import ArpsFit, fit_hyperbolic, months_since_start
from forecasting.backtest import (
    INACTIVE_MONTHS,
    MIN_PRODUCING_MONTHS,
    MIN_TRAIN_MONTHS,
    STREAMS,
    choose_fit_window,
    monthly_volumes,
)

FORECAST_MONTHS = 360   # 30 years
SHORT_FIT_MONTHS = 12   # a fit window with fewer reported months than this gets a caution
RECENT_MONTHS = 6   # months at the end of the fit window compared with the curve
MAX_RECENT_GAP = 0.5   # gap allowed between the two, as a share of reported production
MAX_WAPE = 0.3   # total error allowed in the fit, as a share of production
MAX_ZERO_SHARE = 0.1   # share of zero months in the fit window that gets a caution
MAX_MISSING_SHARE = 0.1   # share of missing months in the fit window that gets a caution

STATUSES = ["ok", "caution", "no_forecast"]   # best to worst

MONTHLY_COLUMNS = ["lease_key", "year_month", "oil_bbl", "gas_mcf"]
SUMMARY_COLUMNS = [
    "lease_key", "stream", "status", "reasons", "produced_to_date", "remaining", "eur",
]


@dataclass
class StreamForecast:
    status: str
    reasons: dict[str, str]   # short name -> sentence to show the user
    volumes: np.ndarray       # one per forecast month


@dataclass
class LeaseForecast:
    lease_key: str
    status: str
    reasons: list[str]        # sentences for both streams
    monthly: pd.DataFrame     # one row per forecast month (MONTHLY_COLUMNS)
    summary: pd.DataFrame     # one row per stream, with the EUR (SUMMARY_COLUMNS)


def find_cautions(
    history: pd.Series, fit_volumes: pd.Series, fit: ArpsFit, stream: str
) -> dict[str, str]:
    """Reasons to be careful with a fitted forecast. Empty if there are none."""
    reasons = {}
    last_report = history.last_valid_index()
    last_production = history.index[history > 0][-1]
    zeros = (fit_volumes == 0).sum()
    missing = fit_volumes.isna().sum()
    curve = pd.Series(fit.rate(np.arange(len(fit_volumes))), index=fit_volumes.index)
    recent = fit_volumes.iloc[-RECENT_MONTHS:].dropna()
    recent_gap = curve[recent.index].sum() - recent.sum()

    if len(history) < MIN_TRAIN_MONTHS:
        reasons["short_history"] = (
            f"This lease has only {len(history)} months of history, "
            "so its long-term decline is hard to judge."
        )
    elif fit.n_months < SHORT_FIT_MONTHS:
        reasons["short_fit"] = (
            f"The {stream} forecast is based on only {fit.n_months} months, "
            "because production peaked or restarted recently."
        )
    if last_report < history.index[-1]:
        reasons["not_reported_lately"] = (
            f"The latest production report is for {last_report:%B %Y}. "
            "What happened after that is not known."
        )
    if history[last_report] == 0:
        reasons["recent_zero"] = (
            f"No {stream} has been reported since {last_production:%B %Y}. "
            "The forecast assumes that production restarts."
        )
    elif abs(recent_gap) > MAX_RECENT_GAP * recent.sum():
        side = "above" if recent_gap > 0 else "below"
        reasons["off_recent_production"] = (
            f"The {stream} forecast starts well {side} what the lease has produced lately."
        )
    if zeros >= MAX_ZERO_SHARE * fit.n_months:
        reasons["often_shut_in"] = (
            f"The lease reported no {stream} in {zeros} of the {fit.n_months} months "
            "used for the forecast."
        )
    if missing >= MAX_MISSING_SHARE * len(fit_volumes):
        reasons["missing_months"] = (
            f"There is no production report for {missing} of the {len(fit_volumes)} months "
            "used for the forecast."
        )
    if fit.quality.wape > MAX_WAPE:
        reasons["poor_fit"] = (
            f"The {stream} production goes up and down too much to follow a steady decline."
        )
    if fit.di < fit.terminal_decline:
        reasons["not_declining"] = (
            f"The {stream} production has hardly fallen over the months used, so the forecast "
            "stays almost level. The long-term total may be too high."
        )
    return reasons


def forecast_stream(
    history: pd.Series,
    stream: str,
    b_bounds: tuple[float, float],
    terminal_decline: float,
    months: int = FORECAST_MONTHS,
) -> StreamForecast:
    """Forecast oil or gas for one lease.

    `history` is the stream's monthly volumes from the lease's first production
    to the cut-off, with missing months as NaN.
    """
    zero = np.zeros(months)
    unknown = np.full(months, np.nan)
    recent = history.iloc[-INACTIVE_MONTHS:]
    producing_months = (history > 0).sum()

    if producing_months == 0:
        return StreamForecast("ok", {}, zero)
    if recent.isna().all():
        text = (
            "There are no production reports for this lease after "
            f"{history.last_valid_index():%B %Y}. "
            "It may have closed or been given a new lease number."
        )
        return StreamForecast("no_forecast", {"no_recent_reports": text}, unknown)
    if not (recent > 0).any():
        last_production = history.index[history > 0][-1]
        text = (
            f"No {stream} has been reported since {last_production:%B %Y}, "
            "so the forecast is zero. "
            "If production restarts, this will be too low."
        )
        return StreamForecast("caution", {"shut_in": text}, zero)
    if producing_months < MIN_PRODUCING_MONTHS:
        text = (
            f"There are too few months with {stream} production to make a forecast: "
            f"{producing_months}, and at least {MIN_PRODUCING_MONTHS} are needed."
        )
        return StreamForecast("no_forecast", {"too_few_months": text}, unknown)

    window = choose_fit_window(history)
    if window is None:
        text = f"The {stream} production peaked too recently to show how fast it will fall."
        return StreamForecast("no_forecast", {"peak_too_recent": text}, unknown)

    fit_volumes = history[window.start:]
    t = months_since_start(fit_volumes.index)
    fit = fit_hyperbolic(t, fit_volumes, b_bounds, terminal_decline)
    if not fit.ok:
        text = f"A decline curve could not be fitted to the {stream} production. {fit.reason}."
        return StreamForecast("no_forecast", {"fit_failed": text}, unknown)

    future = np.arange(len(fit_volumes), len(fit_volumes) + months)
    reasons = find_cautions(history, fit_volumes, fit, stream)
    return StreamForecast("caution" if reasons else "ok", reasons, fit.rate(future))


def forecast_lease(
    production: pd.DataFrame,
    cut_off: str | pd.Timestamp,
    b_bounds: tuple[float, float],
    terminal_decline: float,
    months: int = FORECAST_MONTHS,
) -> LeaseForecast:
    """Forecast one lease from its rows in the production table.

    The cut-off is the latest complete month of the whole table
    (cut_off_from_flags), not the lease's own last month, which would hide that
    it stopped reporting. The terminal decline is nominal and monthly.
    """
    if production["lease_key"].nunique() != 1:
        raise ValueError(f"Expected one lease, got {production['lease_key'].nunique()}")
    if months < 1:
        raise ValueError(f"months must be at least 1, got {months}")
    if terminal_decline is None:
        raise ValueError("terminal_decline is needed to forecast a lease")
    lease_key = production["lease_key"].iloc[0]
    cut_off = pd.Timestamp(cut_off).to_period("M").to_timestamp()   # first of the month
    rows = production[production["year_month"] <= cut_off]
    producing = rows[(rows["oil_bbl"].fillna(0) > 0) | (rows["gas_mcf"].fillna(0) > 0)]

    first_forecast_month = cut_off + pd.DateOffset(months=1)
    monthly = pd.DataFrame({
        "lease_key": lease_key,
        "year_month": pd.date_range(first_forecast_month, periods=months, freq="MS"),
    })
    summary, all_reasons = [], []
    for stream, column in STREAMS.items():
        if producing.empty:
            text = "This lease has no reported oil or gas production."
            forecast = StreamForecast(
                "no_forecast", {"no_production": text}, np.full(months, np.nan)
            )
        else:
            history = monthly_volumes(rows, column, producing["year_month"].min(), cut_off)
            forecast = forecast_stream(history, stream, b_bounds, terminal_decline, months)

        monthly[column] = forecast.volumes
        produced_to_date = float(rows[column].sum())
        remaining = float(forecast.volumes.sum())
        summary.append({
            "lease_key": lease_key,
            "stream": stream,
            "status": forecast.status,
            "reasons": " ".join(forecast.reasons.values()),
            "produced_to_date": produced_to_date,
            "remaining": remaining,
            "eur": produced_to_date + remaining,
        })
        all_reasons.extend(text for text in forecast.reasons.values() if text not in all_reasons)

    return LeaseForecast(
        lease_key=lease_key,
        status=max((row["status"] for row in summary), key=STATUSES.index),
        reasons=all_reasons,
        monthly=monthly[MONTHLY_COLUMNS],
        summary=pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
    )
