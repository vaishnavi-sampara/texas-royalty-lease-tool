"""Tests for pipeline/rrc_files.py: reading raw RRC files and the shared district rule."""

import duckdb
import pytest

from pipeline.build_leases import build_leases
from pipeline.load_production import load_production
from pipeline.load_well_counts import load_well_counts
from pipeline.rrc_files import DISTRICT_TABLE_PATH, dsv_sql, dsv_with_district_sql

CYCLE_HEADER = "}".join([
    "OIL_GAS_CODE", "DISTRICT_NO", "LEASE_NO", "CYCLE_YEAR_MONTH", "LEASE_OIL_PROD_VOL",
    "LEASE_COND_PROD_VOL", "LEASE_GAS_PROD_VOL", "LEASE_CSGD_PROD_VOL", "DISTRICT_NAME",
    "LEASE_NAME", "OPERATOR_NAME", "FIELD_NAME",
])
WELLS_HEADER = "OIL_GAS_CODE}DISTRICT_NO}LEASE_NO}API_COUNTY_CODE}API_UNIQUE_NO}DISTRICT_NAME}COUNTY_NAME"


def write(path, header, rows):
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def districts(path):
    """LEASE_NO -> district for each row, after the district rule."""
    sql = f"SELECT LEASE_NO, DISTRICT_NAME FROM {dsv_with_district_sql(path)}"
    return dict(duckdb.sql(sql).fetchall())


def test_district_rule(tmp_path):
    path = write(tmp_path / "raw.dsv", "LEASE_NO}DISTRICT_NO}DISTRICT_NAME", [
        "1}10}08",   # the name is used
        "2}10}",     # blank: code 10 is District 08
        "3}08}  ",   # blank: code 08 is District 7B, not 08
        "4}11}08",   # a name that is there wins over the code
        "5}99}",     # blank and not in the district table
    ])
    assert districts(path) == {"1": "08", "2": "08", "3": "7B", "4": "08", "5": None}


def test_district_table_has_one_name_per_code():
    rows = duckdb.sql(f"SELECT DISTRICT_NO, DISTRICT_NAME FROM {dsv_sql(DISTRICT_TABLE_PATH)}").fetchall()
    names = dict(rows)
    assert len(names) == len(rows)
    assert (names["08"], names["10"], names["14"]) == ("7B", "08", "10")


def test_reads_text_with_quotes_and_leading_zeros(tmp_path):
    path = write(tmp_path / "it's raw.dsv", "LEASE_NO}LEASE_NAME", ['00123}SMITH "A'])
    assert duckdb.sql(f"SELECT * FROM {dsv_sql(path)}").fetchall() == [("00123", 'SMITH "A')]


@pytest.fixture
def blank_district_files(tmp_path):
    """One lease with a blank district name under code 10 (District 08), one under 08 (7B)."""
    cycle = write(tmp_path / "cycle.dsv", CYCLE_HEADER, [
        f"O}}{code}}}{lease}}}{month}}}100}}0}}0}}0}}}}NAME}}OPERATOR}}FIELD"
        for code, lease in [("10", "11111"), ("08", "22222")]
        for month in ("202001", "202002")
    ])
    wells = write(tmp_path / "wells.dsv", WELLS_HEADER, [
        "O}10}11111}003}00001}}ANDREWS",
        "O}08}22222}059}00002}}CALLAHAN",
    ])
    return cycle, wells


def test_every_loader_uses_the_same_rule(blank_district_files):
    cycle, wells = blank_district_files
    production = load_production(cycle, latest_complete_month="2020-02")
    leases = build_leases(cycle, wells)
    assert set(production["lease_key"]) == {"08-11111-O"}
    assert list(load_well_counts(wells)["lease_key"]) == ["08-11111-O"]
    assert list(leases["lease_key"]) == ["08-11111-O"]
    assert leases.loc[0, ["district", "county", "wells"]].tolist() == ["08", "ANDREWS", 1]
