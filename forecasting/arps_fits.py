"""Arps decline fits: exponential and hyperbolic, with a terminal decline switch.

Fits a decline curve to one lease's monthly production:
- exponential: production falls by the same percentage every month (b = 0)
- hyperbolic: the decline slows down over time; b sets how quickly
- modified hyperbolic: hyperbolic until the decline rate has slowed to the
  terminal decline, then exponential at that rate. A plain hyperbolic curve
  flattens out and overstates late production.

Units and definitions:
- t is months since the first month of the fitting window (0, 1, 2, ...).
  Use months_since_start so that missing months keep their place.
- A month with volume NaN is missing: it is left out of the fit. A zero is a real zero.
- qi is the fitted volume at t = 0, in the same unit as the input (bbl or mcf per month).
- di and the terminal decline are nominal monthly rates. Use
  monthly_nominal_decline to convert an annual percentage.

The limits on b and the terminal decline have no defaults: the caller chooses them.

A fit that can't be made doesn't raise an error. It comes back with ok = False and
a reason. The months to fit are chosen in forecasting/backtest.py (choose_fit_window).
Judging whether a fit is good enough to use is not done here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Search limit that keeps the solver stable: at 5 per month, production falls by
# over 99% in a month on an exponential curve. A fit that stops here lists "di" in at_limit.
MAX_DI = 5.0

# Below this, b or di makes no visible difference to the curve but can break the division.
NEARLY_ZERO = 1e-9

# Starting points: for each b, the di that fits best. The solver runs from the best few
# and keeps the best answer, because a single start can get stuck on a worse curve.
START_DI = np.concatenate([[0.0], np.geomspace(1e-4, MAX_DI, 40)])
START_B_STEPS = 9
SOLVER_STARTS = 4


@dataclass(frozen=True)
class FitQuality:
    """How closely a curve matches actual production. Lower is better, except r_squared."""

    r_squared: float  # 1 is a perfect match; NaN if actual production never changes
    rmse: float       # typical monthly error, in bbl or mcf
    wape: float       # total absolute error / total actual production
    bias: float       # (predicted - actual) / actual, on totals; above 0 = too high


@dataclass(frozen=True)
class ArpsFit:
    """The result of one fit. If ok is False, reason says why and the numbers are None."""

    method: str                            # "exponential" or "hyperbolic"
    ok: bool
    n_months: int                          # months used, without missing ones
    reason: str = ""
    qi: float | None = None
    di: float | None = None
    b: float | None = None                 # has no effect if di is at or below terminal_decline
    terminal_decline: float | None = None
    quality: FitQuality | None = None
    at_limit: tuple[str, ...] = ()         # parameters that ended on a search limit

    def rate(self, t) -> np.ndarray:
        """Monthly volume on the fitted curve at t months after the window's first month."""
        if not self.ok:
            raise ValueError(f"This fit has no curve: {self.reason}")
        return arps_rate(t, self.qi, self.di, self.b, self.terminal_decline)


def monthly_nominal_decline(annual_effective: float) -> float:
    """Convert an annual effective decline (0.08 = production falls 8% in a year)."""
    if not 0 <= annual_effective < 1:
        raise ValueError(f"The annual decline must be from 0 to below 1, got {annual_effective}")
    return -np.log1p(-annual_effective) / 12


def months_since_start(year_month) -> np.ndarray:
    """Months since the first date, so a missing month leaves a gap instead of closing it."""
    dates = pd.DatetimeIndex(year_month)
    months = dates.year * 12 + dates.month
    return np.asarray(months - months.min(), dtype=float)


def arps_rate(t, qi: float, di: float, b: float, terminal_decline: float | None = None) -> np.ndarray:
    """Monthly volume on an Arps curve at t.

    With a terminal decline, the curve is exponential from the month its decline rate
    reaches it. If di is already at or below the terminal decline, the whole curve is
    exponential at di.
    """
    t = np.asarray(t, dtype=float)
    if b < NEARLY_ZERO or di < NEARLY_ZERO or (terminal_decline is not None and di <= terminal_decline):
        return qi * np.exp(-di * t)

    def hyperbolic(months):
        return qi * np.exp(-np.log1p(b * di * months) / b)

    if not terminal_decline:
        return hyperbolic(t)
    switch = (di / terminal_decline - 1) / (b * di)
    after = np.maximum(t - switch, 0)
    return hyperbolic(np.minimum(t, switch)) * np.exp(-terminal_decline * after)


def fit_quality(actual, predicted) -> FitQuality:
    """Compare predicted with actual monthly volumes."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must have the same length, and at least one month")
    error = predicted - actual
    total = actual.sum()
    spread = ((actual - actual.mean()) ** 2).sum()
    return FitQuality(
        r_squared=float(1 - (error**2).sum() / spread) if spread > 0 else float("nan"),
        rmse=float(np.sqrt((error**2).mean())),
        wape=float(np.abs(error).sum() / total) if total > 0 else float("nan"),
        bias=float(error.sum() / total) if total > 0 else float("nan"),
    )


def fit_exponential(t, volume) -> ArpsFit:
    """Fit an exponential decline (b = 0)."""
    return _fit("exponential", t, volume, (0.0, 0.0), None)


def fit_hyperbolic(
    t, volume, b_bounds: tuple[float, float], terminal_decline: float | None = None
) -> ArpsFit:
    """Fit a hyperbolic decline with b kept inside b_bounds.

    With a terminal decline (nominal, monthly), it fits the modified hyperbolic curve,
    so the fitted curve and the forecast are the same curve.
    """
    low, high = b_bounds
    if not 0 <= low <= high < np.inf:
        raise ValueError(f"b_bounds must be (low, high) with 0 <= low <= high, got {b_bounds}")
    if terminal_decline is not None and not 0 < terminal_decline < np.inf:
        raise ValueError(f"The terminal decline must be above 0, got {terminal_decline}")
    return _fit("hyperbolic", t, volume, (float(low), float(high)), terminal_decline)


def _fit(method, t, volume, b_bounds, terminal_decline) -> ArpsFit:
    """Least-squares fit on monthly volumes."""
    t = np.asarray(t, dtype=float)
    volume = np.asarray(volume, dtype=float)
    if t.ndim != 1 or t.shape != volume.shape:
        raise ValueError("t and volume must be lists of the same length")
    reported = ~np.isnan(volume)
    t, volume = t[reported], volume[reported]

    b_is_free = b_bounds[0] < b_bounds[1]
    problem = _find_problem(t, volume, n_parameters=3 if b_is_free else 2)
    if problem:
        return ArpsFit(method, False, len(t), problem)

    scale = volume.max()
    target = volume / scale

    def unpack(params):
        return params[0], params[1] if b_is_free else b_bounds[0]

    def curve(params):
        # For a given di and b, the best qi can be worked out directly.
        shape = arps_rate(t, 1.0, *unpack(params), terminal_decline)
        qi = (target @ shape) / (shape @ shape)
        return qi, qi * shape

    def residuals(params):
        return curve(params)[1] - target

    def misfit(params):
        return (residuals(params) ** 2).sum()

    b_starts = np.linspace(*b_bounds, START_B_STEPS) if b_is_free else [None]
    starts = [
        min(([di] if b is None else [di, b] for di in START_DI), key=misfit) for b in b_starts
    ]
    starts = sorted(starts, key=misfit)[:SOLVER_STARTS]
    lower = [0.0, b_bounds[0]] if b_is_free else [0.0]
    upper = [MAX_DI, b_bounds[1]] if b_is_free else [MAX_DI]

    try:
        results = [
            least_squares(
                residuals, start, bounds=(lower, upper), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12
            )
            for start in starts
        ]
    except (ValueError, np.linalg.LinAlgError) as error:
        return ArpsFit(method, False, len(t), f"The fit failed: {error}")
    results = [result for result in results if result.success]
    if not results:
        return ArpsFit(method, False, len(t), "The fit did not settle on an answer")
    result = min(results, key=lambda r: r.cost)

    di, b = (float(x) for x in unpack(result.x))
    qi = float(curve(result.x)[0] * scale)
    if not np.isfinite([qi, di, b]).all():
        return ArpsFit(method, False, len(t), "The fit did not give usable numbers")

    names = ["di", "b"] if b_is_free else ["di"]
    at_limit = tuple(
        name
        for name, x, low, high in zip(names, result.x, lower, upper)
        if min(x - low, high - x) <= 1e-6 * (high - low)
    )
    quality = fit_quality(volume, arps_rate(t, qi, di, b, terminal_decline))
    return ArpsFit(method, True, len(t), "", qi, di, b, terminal_decline, quality, at_limit)


def _find_problem(t, volume, n_parameters) -> str:
    """Why these months can't be fitted, or an empty string."""
    if not (np.isfinite(t).all() and np.isfinite(volume).all()):
        return "Some months have no date, or a volume that is not a number"
    if (volume < 0).any():
        return "Some volumes are negative"
    if len(np.unique(t)) != len(t):
        return "Some months appear more than once"
    if len(t) <= n_parameters:
        return f"Only {len(t)} reported months; this curve needs at least {n_parameters + 1}"
    if not (volume > 0).any():
        return "No production in these months"
    return ""
