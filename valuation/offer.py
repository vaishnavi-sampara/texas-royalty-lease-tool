"""Offer comparison metrics for Texas oil and gas royalty leases.

Implements:
- Offer cash-flow multiple (offer / initial or trailing average monthly net CF)
- Position within the Low / Base / High valuation range
- Implied annual discount rate (buyer IRR) where NPV(r) == offer
- Discount-rate sensitivity table across configurable annual rates
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from valuation.engine import (
    DEFAULT_DISCOUNT_RATE,
    calculate_monthly_royalty,
    calculate_npv,
)

DEFAULT_SENSITIVITY_RATES: tuple[float, ...] = (0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
IRR_LOWER_BOUND = -0.99
IRR_UPPER_BOUND = 10.0


@dataclass
class OfferComparison:
    """Bundled offer comparison outputs across price scenarios and discount rates."""

    offer_amount: float
    discount_rate: float
    scenarios: pd.DataFrame
    position: dict[str, object] | None
    rate_sensitivity: pd.DataFrame


def _validate_positive_offer(offer_amount: float) -> float:
    offer = float(offer_amount)
    if not np.isfinite(offer) or offer <= 0.0:
        raise ValueError(f"offer_amount must be a finite positive number; got {offer}.")
    return offer


def calculate_offer_multiple(
    offer_amount: float,
    monthly_cash_flows: float | Sequence[float] | np.ndarray,
    window_months: int = 1,
) -> float | None:
    """Return offer divided by average monthly net cash flow over `window_months`.

    Accepts a scalar monthly cash flow or a 1D monthly series (averages the first
    `window_months` entries). Returns None if the average monthly cash flow is <= 0.
    """
    offer = _validate_positive_offer(offer_amount)
    if not isinstance(window_months, (int, np.integer)) or window_months < 1:
        raise ValueError(f"window_months must be a positive integer; got {window_months}.")

    if np.ndim(monthly_cash_flows) == 0:
        avg_cf = float(monthly_cash_flows)
        if not np.isfinite(avg_cf) or avg_cf < 0.0:
            raise ValueError(f"monthly_cash_flows must be finite and non-negative; got {avg_cf}.")
    else:
        arr = np.asarray(monthly_cash_flows, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("monthly_cash_flows must be a non-empty 1D sequence.")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("monthly_cash_flows must contain finite, non-negative numbers.")
        avg_cf = float(np.mean(arr[: int(window_months)]))

    if avg_cf <= 0.0:
        return None
    return float(offer / avg_cf)


def classify_offer_position(
    offer_amount: float,
    low_value: float,
    base_value: float,
    high_value: float,
) -> dict[str, object]:
    """Classify where a purchase offer sits relative to Low, Base, and High values."""
    offer = _validate_positive_offer(offer_amount)
    low, base, high = float(low_value), float(base_value), float(high_value)
    if not all(np.isfinite(v) for v in (low, base, high)):
        raise ValueError("low_value, base_value, and high_value must be finite numbers.")
    if not (low <= base <= high):
        raise ValueError(
            f"Expected low_value <= base_value <= high_value; got ({low}, {base}, {high})."
        )

    if offer < low:
        band = "below_low"
    elif offer < base:
        band = "low_to_base"
    elif offer <= high:
        band = "base_to_high"
    else:
        band = "above_high"

    pct_of_base = float(offer / base) if base > 0.0 else None
    spread = high - low
    range_fraction = float((offer - low) / spread) if spread > 0.0 else None

    return {
        "band": band,
        "offer_amount": offer,
        "low_value": low,
        "base_value": base,
        "high_value": high,
        "pct_of_base": pct_of_base,
        "range_fraction": range_fraction,
    }


def calculate_implied_discount_rate(
    cash_flows: Sequence[float] | np.ndarray,
    offer_amount: float,
    lower_bound: float = IRR_LOWER_BOUND,
    upper_bound: float = IRR_UPPER_BOUND,
) -> float | None:
    """Solve for the annual discount rate r where calculate_npv(cash_flows, r) == offer_amount.

    Returns None if cash flows are all zero or the implied rate falls outside
    [lower_bound, upper_bound].
    """
    offer = _validate_positive_offer(offer_amount)
    cf = np.asarray(cash_flows, dtype=np.float64)
    if cf.ndim != 1 or cf.size == 0:
        raise ValueError("cash_flows must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(cf)) or np.any(cf < 0.0):
        raise ValueError("cash_flows must contain finite, non-negative numbers.")
    if lower_bound <= -1.0 or lower_bound >= upper_bound:
        raise ValueError(f"Invalid rate bounds: ({lower_bound}, {upper_bound}).")

    if float(np.sum(cf)) <= 0.0:
        return None

    def objective(rate: float) -> float:
        return calculate_npv(cf, discount_rate=rate) - offer

    f_low = objective(lower_bound)
    f_high = objective(upper_bound)

    if f_low == 0.0:
        return float(lower_bound)
    if f_high == 0.0:
        return float(upper_bound)
    if f_low < 0.0 or f_high > 0.0:
        return None

    return float(brentq(objective, lower_bound, upper_bound, xtol=1e-9, rtol=1e-9))


def calculate_rate_sensitivity(
    cash_flows: Sequence[float] | np.ndarray,
    discount_rates: Sequence[float] = DEFAULT_SENSITIVITY_RATES,
    offer_amount: float | None = None,
) -> pd.DataFrame:
    """Compute NPV across a grid of annual discount rates (and optional offer ratios)."""
    if len(discount_rates) == 0:
        raise ValueError("discount_rates must contain at least one rate.")
    offer = _validate_positive_offer(offer_amount) if offer_amount is not None else None

    rows = []
    for rate in sorted(float(r) for r in discount_rates):
        npv = calculate_npv(cash_flows, discount_rate=rate)
        row: dict[str, float] = {"discount_rate": rate, "npv": npv}
        if offer is not None:
            row["offer_to_npv"] = float(offer / npv) if npv > 0.0 else float("nan")
            row["npv_minus_offer"] = float(npv - offer)
        rows.append(row)

    return pd.DataFrame(rows)


def compare_offer(
    offer_amount: float,
    oil_bbl: Sequence[float] | np.ndarray,
    gas_mcf: Sequence[float] | np.ndarray,
    royalty_decimal: float,
    scenarios: Mapping[str, Mapping[str, float | Sequence[float]]],
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    oil_deduction_pct: float = 0.0,
    gas_deduction_pct: float = 0.0,
    oil_differential: float = 0.0,
    gas_differential: float = 0.0,
    multiple_window_months: int = 1,
    sensitivity_rates: Sequence[float] = DEFAULT_SENSITIVITY_RATES,
) -> OfferComparison:
    """Evaluate a purchase offer across price scenarios and discount rates."""
    offer = _validate_positive_offer(offer_amount)
    if not scenarios:
        raise ValueError("scenarios must contain at least one scenario.")

    scenario_rows = []
    sensitivity_frames = []

    for name, prices in scenarios.items():
        if "wti_usd_bbl" not in prices or "henry_hub_usd_mmbtu" not in prices:
            raise ValueError(
                f"Scenario '{name}' must define 'wti_usd_bbl' and 'henry_hub_usd_mmbtu'."
            )
        cf = calculate_monthly_royalty(
            oil_bbl=oil_bbl,
            gas_mcf=gas_mcf,
            wti_price=prices["wti_usd_bbl"],
            henry_hub_price=prices["henry_hub_usd_mmbtu"],
            royalty_decimal=royalty_decimal,
            oil_deduction_pct=oil_deduction_pct,
            gas_deduction_pct=gas_deduction_pct,
            oil_differential=oil_differential,
            gas_differential=gas_differential,
        )
        npv = calculate_npv(cf, discount_rate=discount_rate)
        scenario_rows.append(
            {
                "scenario": name,
                "month1_net_cf": float(cf[0]),
                "undiscounted_total": float(np.sum(cf)),
                "npv": npv,
                "offer_to_npv": float(offer / npv) if npv > 0.0 else float("nan"),
                "offer_multiple": calculate_offer_multiple(
                    offer, cf, window_months=multiple_window_months
                ),
                "implied_discount_rate": calculate_implied_discount_rate(cf, offer),
            }
        )
        sens = calculate_rate_sensitivity(
            cf, discount_rates=sensitivity_rates, offer_amount=offer
        )
        sens.insert(0, "scenario", name)
        sensitivity_frames.append(sens)

    scenarios_df = pd.DataFrame(scenario_rows)
    sensitivity_df = pd.concat(sensitivity_frames, ignore_index=True)

    position = None
    indexed = scenarios_df.set_index("scenario")
    if {"low", "base", "high"}.issubset(indexed.index):
        position = classify_offer_position(
            offer_amount=offer,
            low_value=float(indexed.loc["low", "npv"]),
            base_value=float(indexed.loc["base", "npv"]),
            high_value=float(indexed.loc["high", "npv"]),
        )

    return OfferComparison(
        offer_amount=offer,
        discount_rate=float(discount_rate),
        scenarios=scenarios_df,
        position=position,
        rate_sensitivity=sensitivity_df,
    )