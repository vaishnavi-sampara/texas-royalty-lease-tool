"""Download EIA monthly WTI and Henry Hub spot prices with the EIA API.

Writes the two CSV files that pipeline.load_prices reads: a "Month,..." header
line followed by one row per month. Needs a free EIA API key in the
EIA_API_KEY environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_BASE = "https://api.eia.gov/v2"

# name: (API route, series id, CSV header text, file name)
SERIES = {
    "wti": (
        "petroleum/pri/spt",
        "RWTC",
        "Cushing OK WTI Spot Price FOB Dollars per Barrel",
        "Cushing_OK_WTI_Spot_Price_FOB.csv",
    ),
    "henry_hub": (
        "natural-gas/pri/fut",
        "RNGWHHD",
        "Henry Hub Natural Gas Spot Price Dollars per Million Btu",
        "Henry_Hub_Natural_Gas_Spot_Price.csv",
    ),
}


def build_url(route: str, series_id: str, api_key: str) -> str:
    query = urllib.parse.urlencode(
        [
            ("api_key", api_key),
            ("frequency", "monthly"),
            ("data[0]", "value"),
            ("facets[series][]", series_id),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", 0),
            ("length", 5000),
        ]
    )
    return f"{API_BASE}/{route}/data/?{query}"


def fetch_json(url: str) -> dict:
    """GET a URL and return the JSON. Errors never include the URL (it holds the key)."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"EIA request failed with HTTP {error.code}") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach EIA: {error.reason}") from None


def parse_rows(payload: dict, series_id: str) -> list[tuple[str, float]]:
    """Return sorted (YYYY-MM, value) rows, or raise if the response looks wrong."""
    try:
        response = payload["response"]
        data = response["data"]
        total = int(response["total"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Unexpected EIA response format") from None
    if not data:
        raise ValueError(f"EIA returned no rows for {series_id}")
    if len(data) != total:
        raise ValueError(f"EIA returned {len(data)} of {total} rows for {series_id}")

    rows = []
    for item in data:
        if item.get("series") != series_id:
            raise ValueError(f"Unexpected series {item.get('series')!r} in the {series_id} response")
        if item.get("value") in (None, ""):
            continue
        rows.append((str(item["period"]), float(item["value"])))

    periods = [period for period, _ in rows]
    if len(set(periods)) != len(periods):
        raise ValueError(f"Duplicate months in the {series_id} response")
    return sorted(rows)


def write_csv(path: Path, header_text: str, rows: list[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(f"Month,{header_text}\n")
        for period, value in rows:
            f.write(f"{period},{value}\n")


def download_all(api_key: str, output_dir: Path) -> dict[Path, list[tuple[str, float]]]:
    results = {}
    for route, series_id, header_text, file_name in SERIES.values():
        payload = fetch_json(build_url(route, series_id, api_key))
        rows = parse_rows(payload, series_id)
        path = output_dir / file_name
        write_csv(path, header_text, rows)
        results[path] = rows
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EIA monthly WTI and Henry Hub prices.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    api_key = os.environ.get("EIA_API_KEY")
    if not api_key:
        raise SystemExit("Set the EIA_API_KEY environment variable (free key from eia.gov/opendata).")
    try:
        results = download_all(api_key, args.output_dir)
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None

    for path, rows in results.items():
        print(f"Saved {len(rows)} rows to {path} ({rows[0][0]} to {rows[-1][0]})")


if __name__ == "__main__":
    main()