"""Tests for the Streamlit app skeleton, cached data loading, and lease search flow."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from app.main import (
    get_lease_production,
    get_lease_record,
    load_cached_leases,
    load_cached_prices,
    load_cached_production,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def test_cached_sample_loaders_return_data() -> None:
    leases = load_cached_leases()
    production = load_cached_production()
    prices = load_cached_prices()

    assert not leases.empty
    assert {"lease_key", "lease_name", "operator_name", "district"}.issubset(leases.columns)
    assert not production.empty
    assert {"lease_key", "year_month", "oil_bbl", "gas_mcf", "is_complete"}.issubset(production.columns)
    assert {"year_month", "wti_usd_bbl", "henry_hub_usd_mmbtu"}.issubset(prices.columns)


def test_lease_lookup_helpers() -> None:
    leases = load_cached_leases()
    production = load_cached_production()

    rec = get_lease_record(leases, "08-31643-O")
    assert rec is not None
    assert rec["lease_number"] == "31643"
    assert get_lease_record(leases, "99-00000-O") is None

    prod = get_lease_production(production, "08-31643-O")
    assert not prod.empty
    assert prod["year_month"].is_monotonic_increasing


def test_app_renders_initial_search_page_without_error() -> None:
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    assert not at.exception
    assert any("Texas Royalty Lease Evaluation Tool" in t.value for t in at.title)
    assert at.text_input(key="lease_search_query").value == ""
    assert len(at.info) >= 1


def test_search_and_open_lease_and_return_to_search() -> None:
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    # Search by lease number
    at.text_input(key="lease_search_query").set_value("31643").run(timeout=30)
    assert not at.exception
    assert any("Found" in s.value for s in at.success)
    assert at.selectbox(key="selected_lease_select").value == "08-31643-O"

    # Open the selected lease
    at.button(key="open_lease_btn").click().run(timeout=30)
    assert not at.exception
    assert at.session_state["active_lease_key"] == "08-31643-O"
    assert any("08-31643-O" in h.value for h in at.header)
    assert len(at.metric) == 4

    # Navigate back to search
    at.button(key="back_to_search_btn").click().run(timeout=30)
    assert not at.exception
    assert at.session_state["active_lease_key"] is None
    assert at.text_input(key="lease_search_query") is not None


def test_search_no_matches_shows_warning() -> None:
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    at.text_input(key="lease_search_query").set_value("zzzz_no_such_lease").run(timeout=30)
    assert not at.exception
    assert any("No leases found" in w.value for w in at.warning)


def test_methodology_navigation_renders() -> None:
    at = AppTest.from_file(APP_FILE).run(timeout=30)

    at.sidebar.radio(key="nav_page").set_value("Methodology & Assumptions").run(timeout=30)
    assert not at.exception
    assert any("Methodology" in h.value for h in at.header)