"""End-to-end integration tests: sample data -> search -> forecast -> valuation -> offer."""

from pathlib import Path

import pandas as pd
import pytest

from app.search_leases import load_leases, search_leases
from forecasting.lease_forecast import forecast_lease
from valuation.engine import evaluate_scenarios, load_default_scenarios
from valuation.offer import compare_offer

LEASES_PATH = Path("data/sample/leases.parquet")
PRODUCTION_PATH = Path("data/sample/production.parquet")
PRICES_PATH = Path("data/processed/prices.csv")

B_BOUNDS = (0.0, 1.5)
TERMINAL_DECLINE_MONTHLY = 0.005  # ~6% annual nominal


def test_end_to_end_sample_data_through_forecast_valuation_and_offer() -> None:
    if not (LEASES_PATH.exists() and PRODUCTION_PATH.exists() and PRICES_PATH.exists()):
        pytest.skip("Sample data or processed prices not present")

    # 1. Load sample data and find a producing lease via search
    leases = load_leases(LEASES_PATH)
    production = pd.read_parquet(PRODUCTION_PATH)
    production["year_month"] = pd.to_datetime(production["year_month"])
    cut_off = production.loc[production["is_complete"], "year_month"].max()

    matches = search_leases(leases, "31643")
    assert not matches.empty
    lease_key = str(matches.iloc[0]["lease_key"])

    # 2. Forecast the lease (fall back to first forecastable sample lease if 31643 has no_forecast)
    lease_rows = production.loc[production["lease_key"] == lease_key]
    forecast = forecast_lease(
        lease_rows,
        cut_off=cut_off,
        b_bounds=B_BOUNDS,
        terminal_decline=TERMINAL_DECLINE_MONTHLY,
        months=120,
    )
    if forecast.status == "no_forecast":
        for candidate_key in leases["lease_key"]:
            cand_rows = production.loc[production["lease_key"] == candidate_key]
            cand_fcst = forecast_lease(
                cand_rows,
                cut_off=cut_off,
                b_bounds=B_BOUNDS,
                terminal_decline=TERMINAL_DECLINE_MONTHLY,
                months=120,
            )
            if cand_fcst.status != "no_forecast" and (
                cand_fcst.monthly["oil_bbl"].sum() + cand_fcst.monthly["gas_mcf"].sum() > 0
            ):
                forecast = cand_fcst
                break

    assert forecast.status in {"ok", "caution"}
    assert len(forecast.monthly) == 120

    # 3. Load EIA scenarios and value the forecasted volumes
    scenarios = load_default_scenarios(PRICES_PATH)
    oil_vol = forecast.monthly["oil_bbl"].to_numpy()
    gas_vol = forecast.monthly["gas_mcf"].to_numpy()
    nri = 0.015625

    val_df = evaluate_scenarios(
        oil_bbl=oil_vol,
        gas_mcf=gas_vol,
        royalty_decimal=nri,
        scenarios=scenarios,
        discount_rate=0.10,
    ).set_index("scenario")

    assert 0 < val_df.loc["low", "npv"] < val_df.loc["base", "npv"] < val_df.loc["high", "npv"]
    assert val_df.loc["base", "npv"] < val_df.loc["base", "undiscounted_total"]

    # 4. Evaluate an offer equal to Base PV10
    base_pv10 = float(val_df.loc["base", "npv"])
    comparison = compare_offer(
        offer_amount=base_pv10,
        oil_bbl=oil_vol,
        gas_mcf=gas_vol,
        royalty_decimal=nri,
        scenarios=scenarios,
        discount_rate=0.10,
    )

    comp_idx = comparison.scenarios.set_index("scenario")
    assert comparison.position is not None
    assert comparison.position["band"] == "base_to_high"
    assert comparison.position["pct_of_base"] == pytest.approx(1.0)
    assert comp_idx.loc["base", "implied_discount_rate"] == pytest.approx(0.10, abs=1e-4)
    assert comp_idx.loc["base", "offer_multiple"] is not None
    assert comp_idx.loc["base", "offer_multiple"] > 0

    # Rate sensitivity decreases monotonically with higher discount rates for every scenario
    for scen in ("low", "base", "high"):
        scen_sens = comparison.rate_sensitivity.loc[
            comparison.rate_sensitivity["scenario"] == scen
        ]
        assert scen_sens["npv"].is_monotonic_decreasing


def test_no_forecast_lease_is_not_silently_valued_at_zero() -> None:
    """Verify lease_forecast's NaN contract prevents valuing an unforecastable lease at $0."""
    short_history = pd.DataFrame(
        {
            "lease_key": ["08-99999-O", "08-99999-O"],
            "year_month": pd.to_datetime(["2026-06-01", "2026-07-01"]),
            "oil_bbl": [500.0, 480.0],
            "gas_mcf": [1000.0, 950.0],
            "is_complete": [True, True],
        }
    )
    forecast = forecast_lease(
        short_history,
        cut_off="2026-07-01",
        b_bounds=B_BOUNDS,
        terminal_decline=TERMINAL_DECLINE_MONTHLY,
        months=12,
    )
    assert forecast.status == "no_forecast"

    with pytest.raises(ValueError, match="finite"):
        evaluate_scenarios(
            oil_bbl=forecast.monthly["oil_bbl"].to_numpy(),
            gas_mcf=forecast.monthly["gas_mcf"].to_numpy(),
            royalty_decimal=0.015625,
            scenarios={"base": {"wti_usd_bbl": 67.96, "henry_hub_usd_mmbtu": 2.91}},
        )