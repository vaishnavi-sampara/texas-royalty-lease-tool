"""Valuation engine for Texas oil and gas royalty leases.

Implements:
- Historical EIA price scenario calculation (trailing 10-year P25 / P50 / P75)
- Flat or custom monthly commodity price paths with input validation
- Monthly net royalty cash flows with basis differentials, deductions, and TX severance taxes
- Net Present Value (NPV) at an adjustable annual discount rate (default 10% / PV10)

Methodology assumptions:
- Benchmark pricing: Oil is priced against EIA WTI ($/bbl) and gas against EIA
  Henry Hub ($/MMBtu).
- Basis differentials: Optional `oil_differential` ($/bbl) and `gas_differential`
  ($/MMBtu) default to 0.0 and are added to benchmark prices before revenue is
  calculated (use negative values for regional discounts, e.g., -1.50 $/MMBtu
  for Permian Waha gas trading below Henry Hub). Realized prices are floored at $0.
- Gas unit conversion: RRC reports gas in Mcf while Henry Hub is priced per MMBtu;
  this engine assumes 1 Mcf ≈ 1.0 MMBtu.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_PRICES_PATH = Path("data/processed/prices.csv")
DEFAULT_DISCOUNT_RATE = 0.10
DEFAULT_LOOKBACK_YEARS = 10

# Statutory Texas severance tax rates
TX_OIL_SEVERANCE_TAX = 0.046
TX_GAS_SEVERANCE_TAX = 0.075

REQUIRED_PRICE_COLUMNS = ("year_month", "wti_usd_bbl", "henry_hub_usd_mmbtu")


def _to_non_negative_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Convert a 1D sequence to a float64 array and validate it is finite and non-negative."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers (no NaN or inf).")
    if np.any(arr < 0):
        raise ValueError(f"{name} must not contain negative values.")
    return arr


def _validate_rate(value: float, name: str, *, allow_zero: bool = True, allow_one: bool = False) -> float:
    """Validate a fractional rate such as royalty decimal, deduction %, or tax rate."""
    rate = float(value)
    if not np.isfinite(rate):
        raise ValueError(f"{name} must be a finite number.")
    lower_ok = rate >= 0.0 if allow_zero else rate > 0.0
    upper_ok = rate <= 1.0 if allow_one else rate < 1.0
    if not (lower_ok and upper_ok):
        low_sym = "[" if allow_zero else "("
        high_sym = "]" if allow_one else ")"
        raise ValueError(f"{name} must be in {low_sym}0, 1{high_sym}; got {rate}.")
    return rate


def validate_price(price: float | Sequence[float] | np.ndarray, name: str, months: int) -> np.ndarray:
    """Validate a scalar or monthly price series and expand scalars to length `months`."""
    if not isinstance(months, (int, np.integer)) or months < 1:
        raise ValueError(f"months must be a positive integer; got {months}.")

    if np.ndim(price) == 0:
        val = float(price)
        if not np.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be a finite, non-negative number; got {val}.")
        return np.full(int(months), val, dtype=np.float64)

    arr = _to_non_negative_array(price, name)
    if arr.size != int(months):
        raise ValueError(f"{name} length ({arr.size}) must match forecast horizon ({months}).")
    return arr


def compute_historical_scenarios(
    prices_df: pd.DataFrame,
    lookback_years: int = DEFAULT_LOOKBACK_YEARS,
) -> dict[str, dict[str, float]]:
    """Compute Low (P25), Base (P50), and High (P75) prices from trailing EIA history."""
    missing = [c for c in REQUIRED_PRICE_COLUMNS if c not in prices_df.columns]
    if missing:
        raise ValueError(f"prices_df is missing required columns: {missing}")
    if lookback_years < 1:
        raise ValueError(f"lookback_years must be >= 1; got {lookback_years}.")

    df = prices_df.copy()
    df["year_month"] = pd.to_datetime(df["year_month"], errors="coerce")
    df = df.dropna(subset=["year_month"]).sort_values("year_month")
    if df.empty:
        raise ValueError("prices_df contains no valid year_month rows.")

    latest_date = df["year_month"].max()
    cutoff = latest_date - pd.DateOffset(years=lookback_years)
    window = df[df["year_month"] > cutoff]

    wti = pd.to_numeric(window["wti_usd_bbl"], errors="coerce").dropna()
    hh = pd.to_numeric(window["henry_hub_usd_mmbtu"], errors="coerce").dropna()
    if wti.empty or hh.empty:
        raise ValueError("Selected price lookback window has no valid WTI or Henry Hub values.")

    return {
        "low": {
            "wti_usd_bbl": round(float(wti.quantile(0.25)), 2),
            "henry_hub_usd_mmbtu": round(float(hh.quantile(0.25)), 2),
        },
        "base": {
            "wti_usd_bbl": round(float(wti.quantile(0.50)), 2),
            "henry_hub_usd_mmbtu": round(float(hh.quantile(0.50)), 2),
        },
        "high": {
            "wti_usd_bbl": round(float(wti.quantile(0.75)), 2),
            "henry_hub_usd_mmbtu": round(float(hh.quantile(0.75)), 2),
        },
    }


def load_default_scenarios(
    prices_path: Path = DEFAULT_PRICES_PATH,
    lookback_years: int = DEFAULT_LOOKBACK_YEARS,
) -> dict[str, dict[str, float]]:
    """Load data/processed/prices.csv and return Low / Base / High price scenarios."""
    prices_df = pd.read_csv(prices_path)
    return compute_historical_scenarios(prices_df, lookback_years=lookback_years)


def build_price_path(
    wti_price: float | Sequence[float] | np.ndarray,
    henry_hub_price: float | Sequence[float] | np.ndarray,
    months: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return (wti_path, henry_hub_path) arrays of length `months`."""
    wti_path = validate_price(wti_price, "wti_price", months)
    hh_path = validate_price(henry_hub_price, "henry_hub_price", months)
    return wti_path, hh_path


def calculate_monthly_royalty(
    oil_bbl: Sequence[float] | np.ndarray,
    gas_mcf: Sequence[float] | np.ndarray,
    wti_price: float | Sequence[float] | np.ndarray,
    henry_hub_price: float | Sequence[float] | np.ndarray,
    royalty_decimal: float,
    oil_deduction_pct: float = 0.0,
    gas_deduction_pct: float = 0.0,
    oil_severance_tax: float = TX_OIL_SEVERANCE_TAX,
    gas_severance_tax: float = TX_GAS_SEVERANCE_TAX,
    oil_differential: float = 0.0,
    gas_differential: float = 0.0,
) -> np.ndarray:
    """Calculate monthly net royalty cash flows after differentials, deductions, and TX taxes.

    Differentials ($/bbl for oil, $/MMBtu for gas) are added to benchmark prices before
    revenue is calculated (negative values represent discounts, floored at $0).
    Assumes 1 Mcf ≈ 1.0 MMBtu for gas pricing.
    """
    oil = _to_non_negative_array(oil_bbl, "oil_bbl")
    gas = _to_non_negative_array(gas_mcf, "gas_mcf")
    if oil.size != gas.size:
        raise ValueError(f"oil_bbl ({oil.size}) and gas_mcf ({gas.size}) must have the same length.")

    nri = _validate_rate(royalty_decimal, "royalty_decimal", allow_zero=False, allow_one=True)
    oil_ded = _validate_rate(oil_deduction_pct, "oil_deduction_pct", allow_zero=True, allow_one=False)
    gas_ded = _validate_rate(gas_deduction_pct, "gas_deduction_pct", allow_zero=True, allow_one=False)
    oil_tax = _validate_rate(oil_severance_tax, "oil_severance_tax", allow_zero=True, allow_one=False)
    gas_tax = _validate_rate(gas_severance_tax, "gas_severance_tax", allow_zero=True, allow_one=False)

    oil_diff = float(oil_differential)
    gas_diff = float(gas_differential)
    if not np.isfinite(oil_diff):
        raise ValueError(f"oil_differential must be a finite number; got {oil_diff}.")
    if not np.isfinite(gas_diff):
        raise ValueError(f"gas_differential must be a finite number; got {gas_diff}.")

    wti_path, hh_path = build_price_path(wti_price, henry_hub_price, months=oil.size)
    realized_oil_price = np.maximum(wti_path + oil_diff, 0.0)
    realized_gas_price = np.maximum(hh_path + gas_diff, 0.0)

    gross_oil = oil * realized_oil_price * nri
    gross_gas = gas * realized_gas_price * nri

    net_oil = gross_oil * (1.0 - oil_ded) * (1.0 - oil_tax)
    net_gas = gross_gas * (1.0 - gas_ded) * (1.0 - gas_tax)
    return net_oil + net_gas


def calculate_npv(
    cash_flows: Sequence[float] | np.ndarray,
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
) -> float:
    """Discount monthly cash flows at an annual rate using (1 + r)^(t / 12)."""
    cf = np.asarray(cash_flows, dtype=np.float64)
    if cf.ndim != 1 or cf.size == 0:
        raise ValueError("cash_flows must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(cf)):
        raise ValueError("cash_flows must contain only finite numbers.")

    r = float(discount_rate)
    if not np.isfinite(r) or r <= -1.0:
        raise ValueError(f"discount_rate must be finite and > -1.0; got {r}.")

    months = np.arange(1, cf.size + 1, dtype=np.float64)
    discount_factors = (1.0 + r) ** (months / 12.0)
    return float(np.sum(cf / discount_factors))


def evaluate_scenarios(
    oil_bbl: Sequence[float] | np.ndarray,
    gas_mcf: Sequence[float] | np.ndarray,
    royalty_decimal: float,
    scenarios: Mapping[str, Mapping[str, float | Sequence[float]]],
    discount_rate: float = DEFAULT_DISCOUNT_RATE,
    oil_deduction_pct: float = 0.0,
    gas_deduction_pct: float = 0.0,
    oil_differential: float = 0.0,
    gas_differential: float = 0.0,
) -> pd.DataFrame:
    """Evaluate a lease production forecast across multiple price scenarios."""
    if not scenarios:
        raise ValueError("scenarios must contain at least one scenario.")

    rows = []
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
        rows.append(
            {
                "scenario": name,
                "month1_net_cf": float(cf[0]),
                "undiscounted_total": float(np.sum(cf)),
                "npv": calculate_npv(cf, discount_rate=discount_rate),
                "discount_rate": float(discount_rate),
            }
        )

    return pd.DataFrame(rows)