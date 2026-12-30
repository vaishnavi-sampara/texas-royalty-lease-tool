"""Unit tests for valuation/offer.py, including Task 3 worked-example checks."""

import numpy as np
import pytest

from valuation.engine import calculate_npv
from valuation.offer import (
    DEFAULT_SENSITIVITY_RATES,
    calculate_implied_discount_rate,
    calculate_offer_multiple,
    calculate_rate_sensitivity,
    classify_offer_position,
    compare_offer,
)

TASK3_SCENARIOS = {
    "low": {"wti_usd_bbl": 56.22, "henry_hub_usd_mmbtu": 2.54},
    "base": {"wti_usd_bbl": 67.96, "henry_hub_usd_mmbtu": 2.91},
    "high": {"wti_usd_bbl": 78.38, "henry_hub_usd_mmbtu": 3.46},
}


def _exp_decline(q0: float, monthly_decline: float, months: int = 120) -> np.ndarray:
    t = np.arange(1, months + 1, dtype=np.float64)
    return q0 * np.exp(-monthly_decline * t)


def test_offer_multiple_scalar_and_window() -> None:
    assert calculate_offer_multiple(90_000.0, 2_000.0) == pytest.approx(45.0)
    cf = [2_400.0, 2_200.0, 2_000.0, 1_000.0]
    assert calculate_offer_multiple(66_000.0, cf, window_months=3) == pytest.approx(30.0)
    assert calculate_offer_multiple(50_000.0, [0.0, 0.0, 0.0], window_months=3) is None

    with pytest.raises(ValueError, match="offer_amount"):
        calculate_offer_multiple(0.0, 1_000.0)
    with pytest.raises(ValueError, match="window_months"):
        calculate_offer_multiple(50_000.0, cf, window_months=0)


@pytest.mark.parametrize(
    "offer,expected_band,expected_fraction",
    [
        (50_000.0, "below_low", -0.5),
        (65_000.0, "low_to_base", 0.25),
        (75_000.0, "base_to_high", 0.75),
        (90_000.0, "above_high", 1.5),
    ],
)
def test_classify_offer_position_bands(offer, expected_band, expected_fraction) -> None:
    pos = classify_offer_position(offer, low_value=60_000.0, base_value=70_000.0, high_value=80_000.0)
    assert pos["band"] == expected_band
    assert pos["range_fraction"] == pytest.approx(expected_fraction)
    assert pos["pct_of_base"] == pytest.approx(offer / 70_000.0)


def test_classify_offer_position_rejects_misordered_bounds() -> None:
    with pytest.raises(ValueError, match="low_value <= base_value <= high_value"):
        classify_offer_position(70_000.0, low_value=80_000.0, base_value=70_000.0, high_value=60_000.0)


def test_implied_discount_rate_round_trip_and_edge_cases() -> None:
    cf = _exp_decline(1_000.0, 0.02, months=120)
    target_rate = 0.125
    offer = calculate_npv(cf, discount_rate=target_rate)

    solved = calculate_implied_discount_rate(cf, offer)
    assert solved is not None
    assert solved == pytest.approx(target_rate, abs=1e-6)
    assert calculate_npv(cf, discount_rate=solved) == pytest.approx(offer, rel=1e-6)

    # Zero cash flows or extreme offer beyond bounds returns None cleanly
    assert calculate_implied_discount_rate(np.zeros(12), 10_000.0) is None
    assert calculate_implied_discount_rate(cf, 1.0) is None


def test_rate_sensitivity_monotonically_decreasing() -> None:
    cf = _exp_decline(1_000.0, 0.02, months=120)
    sens = calculate_rate_sensitivity(cf, offer_amount=30_000.0)

    assert list(sens["discount_rate"]) == list(DEFAULT_SENSITIVITY_RATES)
    assert sens["npv"].is_monotonic_decreasing
    assert sens.loc[sens["discount_rate"] == 0.0, "npv"].iloc[0] == pytest.approx(float(np.sum(cf)))
    assert {"offer_to_npv", "npv_minus_offer"}.issubset(sens.columns)


def test_compare_offer_matches_task3_worked_examples() -> None:
    """Verify Implied Multiple, Offer/PV10, Buyer IRR, and position against Task 3."""
    # Worked Example 1: Oil-weighted Permian lease, $90,000 offer
    oil1 = _exp_decline(2354.0, 0.025, months=120)
    gas1 = _exp_decline(4000.0, 0.025, months=120)
    comp1 = compare_offer(
        offer_amount=90_000.0,
        oil_bbl=oil1,
        gas_mcf=gas1,
        royalty_decimal=0.015625,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.10,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
        multiple_window_months=1,
    )
    s1 = comp1.scenarios.set_index("scenario")
    assert comp1.position is not None
    assert comp1.position["band"] == "above_high"
    assert s1.loc["low", "offer_multiple"] == pytest.approx(46.2, abs=0.1)
    assert s1.loc["base", "offer_multiple"] == pytest.approx(38.3, abs=0.1)
    assert s1.loc["high", "offer_multiple"] == pytest.approx(33.2, abs=0.1)
    assert s1.loc["low", "implied_discount_rate"] == pytest.approx(-0.058, abs=0.002)
    assert s1.loc["base", "implied_discount_rate"] == pytest.approx(0.002, abs=0.002)
    assert s1.loc["high", "implied_discount_rate"] == pytest.approx(0.057, abs=0.002)

    # Worked Example 2: Gas-weighted mature lease, $75,000 offer
    oil2 = _exp_decline(50.0, 0.015, months=120)
    gas2 = _exp_decline(150000.0, 0.015, months=120)
    comp2 = compare_offer(
        offer_amount=75_000.0,
        oil_bbl=oil2,
        gas_mcf=gas2,
        royalty_decimal=0.005,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.10,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
        multiple_window_months=1,
    )
    s2 = comp2.scenarios.set_index("scenario")
    assert comp2.position is not None
    assert comp2.position["band"] == "base_to_high"
    assert s2.loc["low", "offer_multiple"] == pytest.approx(50.4, abs=0.1)
    assert s2.loc["base", "offer_multiple"] == pytest.approx(44.0, abs=0.1)
    assert s2.loc["high", "offer_multiple"] == pytest.approx(37.0, abs=0.1)
    assert s2.loc["low", "implied_discount_rate"] == pytest.approx(0.031, abs=0.002)
    assert s2.loc["base", "implied_discount_rate"] == pytest.approx(0.075, abs=0.002)
    assert s2.loc["high", "implied_discount_rate"] == pytest.approx(0.139, abs=0.002)