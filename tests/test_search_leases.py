"""Tests for app/search_leases.py, using the sample leases table in data/sample/."""

import pytest

from app.search_leases import RESULT_COLUMNS, load_leases, search_leases

LEASES = load_leases()


@pytest.mark.parametrize("query", ["31643", "YATER -B-"])
def test_exact_match(query):
    df = search_leases(LEASES, query)
    assert list(df["lease_key"]) == ["08-31643-O"]
    assert df.loc[0, "district"] == "08"
    assert df.loc[0, "county"] == "MIDLAND"
    assert df.loc[0, "operator_name"] == "PIONEER NATURAL RES. USA, INC."


@pytest.mark.parametrize(
    "query, lease_key",
    [("2154", "08-21545-O"), ("YATER", "08-31643-O"), ("GAS(USA)", "08-37657-O")],
)
def test_partial_match(query, lease_key):
    assert list(search_leases(LEASES, query)["lease_key"]) == [lease_key]


@pytest.mark.parametrize("query", ["yater -b-", "Yater -B-", "  31643 "])
def test_case_and_spaces_ignored(query):
    assert list(search_leases(LEASES, query)["lease_key"]) == ["08-31643-O"]


@pytest.mark.parametrize("query", ["zzzz", "", "   "])
def test_no_match(query):
    df = search_leases(LEASES, query)
    assert df.empty
    assert list(df.columns) == RESULT_COLUMNS


def test_multiple_matches():
    assert len(search_leases(LEASES, "powell")) == 5

    df = search_leases(LEASES, "longfellow")
    assert len(df) == 7
    assert (df["operator_name"] == "LONGFELLOW ENERGY, LP").all()


def test_same_lease_name():
    # Three different leases are named WEST RANCH; all of them should come back
    df = search_leases(LEASES, "west ranch")
    assert list(df["lease_number"]) == ["212044", "227195", "249291"]
    assert list(df.columns) == RESULT_COLUMNS


def test_special_characters():
    assert len(search_leases(LEASES, "e&p")) == 28
    assert len(search_leases(LEASES, "(")) == 2
    assert search_leases(LEASES, "j.e.").empty  # '.' is not a wildcard


def test_lease_number_keeps_leading_zero():
    assert list(search_leases(LEASES, "039521")["lease_number"]) == ["039521"]
