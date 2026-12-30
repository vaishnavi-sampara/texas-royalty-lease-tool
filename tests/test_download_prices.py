import pytest

from pipeline import download_prices, load_prices


def payload(rows, series="RWTC", total=None):
    data = [{"period": p, "series": series, "value": v} for p, v in rows]
    return {"response": {"total": len(data) if total is None else total, "data": data}}


def test_parse_rows_sorts_and_converts():
    result = download_prices.parse_rows(payload([("2026-02", "90.5"), ("2026-01", 88.0)]), "RWTC")
    assert result == [("2026-01", 88.0), ("2026-02", 90.5)]


def test_parse_rows_skips_missing_values():
    result = download_prices.parse_rows(payload([("2026-01", 88.0), ("2026-02", None)]), "RWTC")
    assert result == [("2026-01", 88.0)]


def test_parse_rows_rejects_partial_response():
    with pytest.raises(ValueError, match="1 of 5"):
        download_prices.parse_rows(payload([("2026-01", 88.0)], total=5), "RWTC")


def test_parse_rows_rejects_wrong_series():
    with pytest.raises(ValueError, match="Unexpected series"):
        download_prices.parse_rows(payload([("2026-01", 88.0)], series="RBRTE"), "RWTC")


def test_parse_rows_rejects_empty_and_duplicate_months():
    with pytest.raises(ValueError, match="no rows"):
        download_prices.parse_rows(payload([]), "RWTC")
    with pytest.raises(ValueError, match="Duplicate"):
        download_prices.parse_rows(payload([("2026-01", 1.0), ("2026-01", 2.0)]), "RWTC")


def test_written_csv_is_readable_by_the_price_loader(tmp_path):
    path = tmp_path / "wti.csv"
    download_prices.write_csv(
        path, "Cushing OK WTI Spot Price FOB Dollars per Barrel", [("2026-01", 88.0), ("2026-02", 90.5)]
    )
    df = load_prices.load_eia_series(path, "wti_usd_bbl")
    assert df.year_month.tolist() == ["2026-01-01", "2026-02-01"]
    assert df.wti_usd_bbl.tolist() == [88.0, 90.5]