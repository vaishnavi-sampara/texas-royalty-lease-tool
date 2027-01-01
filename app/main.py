"""Streamlit application skeleton for the Texas Royalty Lease Evaluation Tool.

Provides:
- Cached loading of sample leases, production history, and EIA prices
- Lease search by RRC Lease ID, lease name, or operator (via app/search_leases.py)
- Lease detail view with structured skeleton tabs for History, Forecast,
  Valuation & Offer Comparison, and Methodology & Assumptions
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.search_leases import load_leases, search_leases
from app.data_loader import DataPaths, get_configured_data_url, resolve_data_paths

SOURCE_LABELS = {
    "release": "GitHub Release (Processed)",
    "local_processed": "Local Processed",
    "sample": "Sample Data (District 08)",
}

DEFAULT_LEASES_PATH = REPO_ROOT / "data" / "sample" / "leases.parquet"
DEFAULT_PRODUCTION_PATH = REPO_ROOT / "data" / "sample" / "production.parquet"
DEFAULT_PRICES_PATH = REPO_ROOT / "data" / "processed" / "prices.csv"

DISCLAIMER_TEXT = (
    "Informational estimates only — not an appraisal, legal advice, or financial "
    "recommendation. No personal user data is stored."
)


@st.cache_data(show_spinner="Loading sample leases...")
def load_cached_leases(path: str = str(DEFAULT_LEASES_PATH)) -> pd.DataFrame:
    """Load and cache the leases table."""
    return load_leases(Path(path))


@st.cache_data(show_spinner="Loading sample production history...")
def load_cached_production(path: str = str(DEFAULT_PRODUCTION_PATH)) -> pd.DataFrame:
    """Load and cache the monthly production table."""
    df = pd.read_parquet(Path(path))
    if "year_month" in df.columns:
        df["year_month"] = pd.to_datetime(df["year_month"])
    return df


@st.cache_data(show_spinner="Loading EIA price history...")
def load_cached_prices(path: str = str(DEFAULT_PRICES_PATH)) -> pd.DataFrame:
    """Load and cache the processed EIA monthly spot prices."""
    price_path = Path(path)
    if not price_path.exists():
        return pd.DataFrame(columns=["year_month", "wti_usd_bbl", "henry_hub_usd_mmbtu"])
    df = pd.read_csv(price_path)
    if "year_month" in df.columns:
        df["year_month"] = pd.to_datetime(df["year_month"])
    return df


def format_lease_option(row: pd.Series) -> str:
    """Format a disambiguated label for selecting a lease from search results."""
    county = row.get("county") or "Unknown County"
    return (
        f"{row['lease_key']} | {row['lease_name']} "
        f"({row['operator_name']} — Dist. {row['district']}, {county})"
    )


def get_lease_record(leases_df: pd.DataFrame, lease_key: str) -> pd.Series | None:
    """Return the single lease row matching `lease_key`, or None if not found."""
    matches = leases_df.loc[leases_df["lease_key"] == lease_key]
    if matches.empty:
        return None
    return matches.iloc[0]


def get_lease_production(production_df: pd.DataFrame, lease_key: str) -> pd.DataFrame:
    """Return monthly production rows for one lease sorted chronologically."""
    df = production_df.loc[production_df["lease_key"] == lease_key].copy()
    if "year_month" in df.columns:
        df = df.sort_values("year_month")
    return df.reset_index(drop=True)


def render_sidebar(
    leases_df: pd.DataFrame,
    production_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    data_paths: DataPaths | None = None,
) -> str:
    """Render sidebar navigation, cached dataset status, and PRD disclaimer."""
    st.sidebar.title("TX Royalty Tool")
    nav_choice = st.sidebar.radio(
        "Navigation",
        options=["Search & Lease View", "Methodology & Assumptions"],
        key="nav_page",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Dataset Status (Cached)")
    complete_months = production_df.loc[production_df["is_complete"], "year_month"]
    latest_complete = complete_months.max().strftime("%b %Y") if not complete_months.empty else "N/A"
    source_label = SOURCE_LABELS.get(data_paths.source, "Sample Data") if data_paths else "Sample Data"
    st.sidebar.caption(
        f"- **Data Source:** {source_label}\n"
        f"- **Leases Loaded:** {len(leases_df):,}\n"
        f"- **Complete Production Thru:** {latest_complete}\n"
        f"- **EIA Price Months:** {len(prices_df):,}"
    )
    if data_paths and data_paths.warning:
        st.sidebar.warning(data_paths.warning)

    st.sidebar.divider()
    st.sidebar.warning(DISCLAIMER_TEXT)
    return nav_choice


def render_methodology() -> None:
    """Render the transparent methodology, assumptions, and limitations view (FR-8)."""
    st.header("Methodology, Assumptions & Limitations")
    st.markdown(
        """
        ### Data Sources & Rules
        - **Production & Lease Metadata:** Texas Railroad Commission (RRC) Production Data Query Dump.
        - **Commodity Prices:** EIA Cushing OK WTI crude oil and Henry Hub natural gas monthly spot prices.
        - **Reporting Lag:** Recent incomplete months (`is_complete = False`) are excluded from decline-curve fitting.
        - **Lease Identification:** All history is keyed on `lease_key` (`district-lease_number-oil_gas_code`).

        ### Valuation Assumptions
        - **Price Scenarios:** Trailing 10-year EIA percentiles — Low (P25), Base (P50), and High (P75), with user overrides.
        - **Taxes & Deductions:** Statutory Texas severance taxes (4.6% oil, 7.5% gas) plus optional user-entered deductions and regional basis differentials (e.g., Permian Waha gas discount).
        - **Gas Conversion:** Assumes `1 Mcf ≈ 1.0 MMBtu`.
        - **Discounting:** Monthly net cash flows discounted at `(1 + r)^(t/12)` with a default 10% annual rate (PV10).

        ### Limitations & Out of Scope
        - Public RRC records do not include lease-specific deduction clauses or Natural Gas Liquids (NGLs).
        - Covers producing Texas leases only (no non-producing/unleased acreage or other states).
        - No user accounts, login, or saved personal data.
        """
    )
    st.info(DISCLAIMER_TEXT)

def _open_lease(lease_key: str) -> None:
    """Callback to set the active lease before Streamlit reruns."""
    st.session_state["active_lease_key"] = lease_key


def _close_lease() -> None:
    """Callback to clear the active lease and return to search."""
    st.session_state["active_lease_key"] = None

def render_lease_detail(
    lease_row: pd.Series,
    production_df: pd.DataFrame,
) -> None:
    """Render the opened lease detail skeleton with PRD-mapped tabs."""
    st.button(
        "← Back to Search",
        key="back_to_search_btn",
        on_click=_close_lease,
    )

    lease_key = str(lease_row["lease_key"])
    lease_name = str(lease_row["lease_name"])
    lease_type = "Oil Lease" if lease_row.get("oil_gas_code") == "O" else "Gas Lease"

    st.header(f"{lease_name} ({lease_key})")

    lease_prod = get_lease_production(production_df, lease_key)
    complete_prod = lease_prod.loc[lease_prod["is_complete"]] if not lease_prod.empty else lease_prod

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Operator", str(lease_row.get("operator_name", "N/A")))
    col2.metric(
        "District / County",
        f"Dist. {lease_row.get('district', 'N/A')} • {lease_row.get('county') or 'N/A'}",
    )
    col3.metric("Type / Wells", f"{lease_type} • {int(lease_row.get('wells', 0))} wells")

    if not complete_prod.empty:
        latest = complete_prod.iloc[-1]
        latest_label = latest["year_month"].strftime("%b %Y")
        latest_val = f"{latest['oil_bbl']:,.0f} bbl | {latest['gas_mcf']:,.0f} Mcf"
    else:
        latest_label, latest_val = "Latest Complete", "No records"
    col4.metric(f"Latest Complete ({latest_label})", latest_val)

    tab_hist, tab_fcst, tab_val, tab_method = st.tabs(
        [
            "Production History",
            "Decline Forecast",
            "Valuation & Offer Comparison",
            "Assumptions & Methodology",
        ]
    )

    with tab_hist:
        st.subheader("Historical Production (Sample Data)")
        if lease_prod.empty:
            st.warning("No production rows found for this lease in the loaded dataset.")
        else:
            st.caption(
                f"Showing {len(complete_prod)} complete months "
                f"({len(lease_prod)} total rows including reporting-lag months)."
            )
            display_df = lease_prod[["year_month", "oil_bbl", "gas_mcf", "is_complete"]].copy()
            display_df["year_month"] = display_df["year_month"].dt.strftime("%Y-%m-%d")
            st.dataframe(display_df.sort_values("year_month", ascending=False), hide_index=True)

    with tab_fcst:
        st.subheader("Production Decline Forecast")
        st.info(
            "App skeleton placeholder: Arps decline-curve charts and backtest metrics "
            "(`forecasting/arps_fits.py`) will be wired in the next UI task."
        )

    with tab_val:
        st.subheader("Royalty Valuation & Offer Comparison")
        st.info(
            "App skeleton placeholder: Royalty decimal (NRI), EIA/custom price scenarios, "
            "PV10 range (`valuation/engine.py`), offer comparison, and report export "
            "will be wired in the upcoming valuation UI task."
        )

    with tab_method:
        render_methodology()


def render_search_page(leases_df: pd.DataFrame) -> None:
    """Render the lease search page and handle opening a selected lease (FR-1)."""
    st.header("Find a Texas Oil or Gas Lease")
    st.write(
        "Search by **Texas RRC Lease Number**, **Lease Name**, or **Operator Name** "
        "(partial, case-insensitive match)."
    )

    query = st.text_input(
        "Search leases",
        placeholder="e.g., 31643, YATER, or PIONEER",
        key="lease_search_query",
        help="Check your monthly royalty check stub for your RRC Lease ID or Lease Name.",
    )

    if not query.strip():
        st.info(
            f"Enter a lease number, lease name, or operator above to search "
            f"{len(leases_df):,} sample District 08 leases."
        )
        return

    results = search_leases(leases_df, query)
    if results.empty:
        st.warning(f"No leases found matching '{query.strip()}'. Try a shorter name or lease number.")
        return

    st.success(f"Found {len(results)} matching lease(s).")
    st.dataframe(results, hide_index=True)

    options = results["lease_key"].tolist()
    labels = {row["lease_key"]: format_lease_option(row) for _, row in results.iterrows()}

    selected_key = st.selectbox(
        "Select a lease to open",
        options=options,
        format_func=lambda k: labels[k],
        key="selected_lease_select",
    )

    st.button(
        "Open Lease",
        type="primary",
        key="open_lease_btn",
        on_click=_open_lease,
        args=(selected_key,),
    )


def main() -> None:
    """Main Streamlit application entrypoint."""
    st.set_page_config(
        page_title="Texas Royalty Lease Evaluation Tool",
        layout="wide",
    )
    st.title("Texas Royalty Lease Evaluation Tool")

    data_paths = resolve_data_paths(base_url=get_configured_data_url())
    leases_df = load_cached_leases(str(data_paths.leases_path))
    production_df = load_cached_production(str(data_paths.production_path))
    prices_df = load_cached_prices(str(data_paths.prices_path))

    if "active_lease_key" not in st.session_state:
        st.session_state["active_lease_key"] = None

    nav_choice = render_sidebar(leases_df, production_df, prices_df, data_paths=data_paths)

    if nav_choice == "Methodology & Assumptions":
        render_methodology()
        return

    active_key = st.session_state.get("active_lease_key")
    if active_key:
        lease_row = get_lease_record(leases_df, active_key)
        if lease_row is not None:
            render_lease_detail(lease_row, production_df)
            return
        st.session_state["active_lease_key"] = None

    render_search_page(leases_df)


if __name__ == "__main__":
    main()