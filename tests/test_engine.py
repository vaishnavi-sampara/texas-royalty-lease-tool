"""Unit tests for valuation/engine.py, including Task 3 worked-example checks."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from valuation.engine import (
    build_price_path,
    calculate_monthly_royalty,
    calculate_npv,
    compute_historical_scenarios,
    evaluate_scenarios,
    load_default_scenarios,
    validate_price,
)

TASK3_SCENARIOS = {
    "low": {"wti_usd_bbl": 56.22, "henry_hub_usd_mmbtu": 2.54},
    "base": {"wti_usd_bbl": 67.96, "henry_hub_usd_mmbtu": 2.91},
    "high": {"wti_usd_bbl": 78.38, "henry_hub_usd_mmbtu": 3.46},
}


def _exp_decline(q0: float, monthly_decline: float, months: int = 120) -> np.ndarray:
    t = np.arange(1, months + 1, dtype=np.float64)
    return q0 * np.exp(-monthly_decline * t)


def test_compute_historical_scenarios_trailing_window() -> None:
    dates = pd.date_range("2010-01-01", "2026-10-01", freq="MS")
    wti = np.where(dates.year <= 2016, 10.0, 70.0)
    hh = np.where(dates.year <= 2016, 1.0, 3.0)
    df = pd.DataFrame({"year_month": dates, "wti_usd_bbl": wti, "henry_hub_usd_mmbtu": hh})

    scenarios = compute_historical_scenarios(df, lookback_years=10)

    assert set(scenarios.keys()) == {"low", "base", "high"}
    assert scenarios["base"]["wti_usd_bbl"] == pytest.approx(70.0)
    assert scenarios["base"]["henry_hub_usd_mmbtu"] == pytest.approx(3.0)


def test_load_default_scenarios_matches_processed_prices() -> None:
    prices_path = Path("data/processed/prices.csv")
    if not prices_path.exists():
        pytest.skip("data/processed/prices.csv not present")

    scenarios = load_default_scenarios(prices_path)

    assert set(scenarios.keys()) == {"low", "base", "high"}
    for col in ("wti_usd_bbl", "henry_hub_usd_mmbtu"):
        low, base, high = (
            scenarios["low"][col],
            scenarios["base"][col],
            scenarios["high"][col],
        )
        assert 0 < low < base < high


def test_build_price_path_scalar_and_array() -> None:
    wti_flat, hh_flat = build_price_path(70.0, 3.0, months=3)
    assert np.allclose(wti_flat, [70.0, 70.0, 70.0])
    assert np.allclose(hh_flat, [3.0, 3.0, 3.0])

    wti_curve, hh_curve = build_price_path([65.0, 70.0, 75.0], [2.5, 3.0, 3.5], months=3)
    assert np.allclose(wti_curve, [65.0, 70.0, 75.0])
    assert np.allclose(hh_curve, [2.5, 3.0, 3.5])


@pytest.mark.parametrize(
    "bad_price,months",
    [
        (-5.0, 3),
        (float("nan"), 3),
        ([70.0, 75.0], 3),
        ([70.0, -1.0, 75.0], 3),
        (70.0, 0),
    ],
)
def test_validate_price_rejects_invalid_inputs(bad_price, months) -> None:
    with pytest.raises(ValueError):
        validate_price(bad_price, "wti_price", months)


def test_calculate_monthly_royalty_validation() -> None:
    with pytest.raises(ValueError, match="royalty_decimal"):
        calculate_monthly_royalty([100.0], [100.0], 70.0, 3.0, royalty_decimal=0.0)
    with pytest.raises(ValueError, match="royalty_decimal"):
        calculate_monthly_royalty([100.0], [100.0], 70.0, 3.0, royalty_decimal=1.5)
    with pytest.raises(ValueError, match="oil_deduction_pct"):
        calculate_monthly_royalty([100.0], [100.0], 70.0, 3.0, royalty_decimal=0.2, oil_deduction_pct=1.0)
    with pytest.raises(ValueError, match="same length"):
        calculate_monthly_royalty([100.0, 90.0], [100.0], 70.0, 3.0, royalty_decimal=0.2)
    with pytest.raises(ValueError, match="negative"):
        calculate_monthly_royalty([-10.0], [100.0], 70.0, 3.0, royalty_decimal=0.2)


def test_calculate_npv_zero_and_adjustable_discount_rate() -> None:
    cf = np.array([100.0] * 12)
    assert calculate_npv(cf, discount_rate=0.0) == pytest.approx(1200.0)
    pv10 = calculate_npv(cf, discount_rate=0.10)
    pv15 = calculate_npv(cf, discount_rate=0.15)
    assert pv15 < pv10 < 1200.0

    with pytest.raises(ValueError, match="discount_rate"):
        calculate_npv(cf, discount_rate=-1.0)


def test_worked_example_1_oil_weighted_permian_lease() -> None:
    """Matches Task 3 Worked Example 1 (WAR ADMIRAL #51581 inspired)."""
    oil = _exp_decline(2354.0, 0.025, months=120)
    gas = _exp_decline(4000.0, 0.025, months=120)

    res_pv10 = evaluate_scenarios(
        oil_bbl=oil,
        gas_mcf=gas,
        royalty_decimal=0.015625,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.10,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
    ).set_index("scenario")

    res_pv15 = evaluate_scenarios(
        oil_bbl=oil,
        gas_mcf=gas,
        royalty_decimal=0.015625,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.15,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
    ).set_index("scenario")

    assert res_pv10.loc["low", "month1_net_cf"] == pytest.approx(1949.55, abs=0.01)
    assert res_pv10.loc["base", "month1_net_cf"] == pytest.approx(2348.97, abs=0.01)
    assert res_pv10.loc["high", "month1_net_cf"] == pytest.approx(2714.10, abs=0.01)

    assert res_pv10.loc["low", "undiscounted_total"] == pytest.approx(75030.0, abs=1.0)
    assert res_pv10.loc["base", "undiscounted_total"] == pytest.approx(90402.0, abs=1.0)
    assert res_pv10.loc["high", "undiscounted_total"] == pytest.approx(104454.0, abs=1.0)

    assert res_pv10.loc["low", "npv"] == pytest.approx(58539.0, abs=1.0)
    assert res_pv10.loc["base", "npv"] == pytest.approx(70532.0, abs=1.0)
    assert res_pv10.loc["high", "npv"] == pytest.approx(81496.0, abs=1.0)

    assert res_pv15.loc["low", "npv"] == pytest.approx(52893.0, abs=1.0)
    assert res_pv15.loc["base", "npv"] == pytest.approx(63729.0, abs=1.0)
    assert res_pv15.loc["high", "npv"] == pytest.approx(73636.0, abs=1.0)


def test_worked_example_2_gas_weighted_mature_lease() -> None:
    """Matches Task 3 Worked Example 2 (gas-weighted mature lease)."""
    oil = _exp_decline(50.0, 0.015, months=120)
    gas = _exp_decline(150000.0, 0.015, months=120)

    res_pv10 = evaluate_scenarios(
        oil_bbl=oil,
        gas_mcf=gas,
        royalty_decimal=0.005,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.10,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
    ).set_index("scenario")

    res_pv15 = evaluate_scenarios(
        oil_bbl=oil,
        gas_mcf=gas,
        royalty_decimal=0.005,
        scenarios=TASK3_SCENARIOS,
        discount_rate=0.15,
        oil_deduction_pct=0.05,
        gas_deduction_pct=0.15,
    ).set_index("scenario")

    assert res_pv10.loc["low", "month1_net_cf"] == pytest.approx(1488.06, abs=0.01)
    assert res_pv10.loc["base", "month1_net_cf"] == pytest.approx(1705.61, abs=0.01)
    assert res_pv10.loc["high", "month1_net_cf"] == pytest.approx(2027.44, abs=0.01)

    assert res_pv10.loc["low", "undiscounted_total"] == pytest.approx(83428.0, abs=1.0)
    assert res_pv10.loc["base", "undiscounted_total"] == pytest.approx(95625.0, abs=1.0)
    assert res_pv10.loc["high", "undiscounted_total"] == pytest.approx(113669.0, abs=1.0)

    assert res_pv10.loc["low", "npv"] == pytest.approx(60940.0, abs=1.0)
    assert res_pv10.loc["base", "npv"] == pytest.approx(69849.0, abs=1.0)
    assert res_pv10.loc["high", "npv"] == pytest.approx(83029.0, abs=1.0)

    assert res_pv15.loc["low", "npv"] == pytest.approx(53650.0, abs=1.0)
    assert res_pv15.loc["base", "npv"] == pytest.approx(61494.0, abs=1.0)
    assert res_pv15.loc["high", "npv"] == pytest.approx(73097.0, abs=1.0)

def test_gas_differential_lowers_value() -> None:
    """A negative gas differential (e.g., Waha below Henry Hub) lowers CF and NPV."""
    oil = _exp_decline(50.0, 0.015, months=120)
    gas = _exp_decline(150000.0, 0.015, months=120)

    # 1. Direct cash flow check: $2.91 Henry Hub with -$1.50 differential == $1.41 realized gas
    cf_baseline = calculate_monthly_royalty(oil, gas, 67.96, 2.91, royalty_decimal=0.005)
    cf_waha = calculate_monthly_royalty(
        oil, gas, 67.96, 2.91, royalty_decimal=0.005, gas_differential=-1.50
    )
    cf_equiv = calculate_monthly_royalty(oil, gas, 67.96, 1.41, royalty_decimal=0.005)

    assert np.all(cf_waha < cf_baseline)
    assert np.allclose(cf_waha, cf_equiv)

    # 2. Scenario evaluation check: NPV drops across Low / Base / High
    base_res = evaluate_scenarios(oil, gas, royalty_decimal=0.005, scenarios=TASK3_SCENARIOS).set_index("scenario")
    waha_res = evaluate_scenarios(
        oil, gas, royalty_decimal=0.005, scenarios=TASK3_SCENARIOS, gas_differential=-1.50
    ).set_index("scenario")

    for scen in ("low", "base", "high"):
        assert waha_res.loc[scen, "npv"] < base_res.loc[scen, "npv"]
        assert waha_res.loc[scen, "undiscounted_total"] < base_res.loc[scen, "undiscounted_total"]

    # 3. Realized price floors at $0 when discount exceeds benchmark price
    cf_floored = calculate_monthly_royalty(
        [0.0], [1000.0], 67.96, 2.91, royalty_decimal=0.005, gas_differential=-5.00
    )
    assert cf_floored[0] == pytest.approx(0.0)

    # 4. Non-finite differential is rejected
    with pytest.raises(ValueError, match="gas_differential"):
        calculate_monthly_royalty([100.0], [100.0], 67.96, 2.91, royalty_decimal=0.005, gas_differential=float("nan"))