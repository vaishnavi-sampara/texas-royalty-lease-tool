# Pipeline guide

The pipeline turns raw RRC and EIA files into the tables the rest of the tool uses.
The table formats and data rules are in [data_contracts.md](data_contracts.md).
To load a new RRC dump, follow [refresh_runbook.md](refresh_runbook.md).

## Run it
With the raw files in `data/raw/`:

    python -m pipeline.run_pipeline --rrc-download-date 2026-11-10

`--rrc-download-date` is the date the dump was downloaded. Use `--help` to see the options
for reading files from another folder or writing somewhere else.

The steps run in this order:

| Step | Module | Reads | Writes |
|---|---|---|---|
| 1. Production | `load_production.py` | lease cycle table | `production.parquet` |
| 2. Leases | `build_leases.py`, `load_well_counts.py` | lease cycle and well completion tables | `leases.parquet` |
| 3. Prices | `load_prices.py` | two EIA price files | `prices.csv` |
| 4. Vintage | `run_pipeline.py` | date range table | `vintage.json` |
| 5. Checks | `data_quality_checks.py` | the files just written | nothing |

Everything is written to `data/processed/`. If a check fails, the command stops with a list
of the problems. The files stay there so you can look at them, but don't use them.

## Raw files
These go in `data/raw/`, which is not in Git:

| File | Source |
|---|---|
| `OG_LEASE_CYCLE_DATA_TABLE.dsv` (about 13 GB) | RRC dump |
| `OG_WELL_COMPLETION_DATA_TABLE.dsv` | RRC dump |
| `GP_DATE_RANGE_CYCLE_DATA_TABLE.dsv` | RRC dump |
| `Cushing_OK_WTI_Spot_Price_FOB.csv` | EIA |
| `Henry_Hub_Natural_Gas_Spot_Price.csv` | EIA |

`data/reference/GP_DISTRICT_DATA_TABLE.dsv` is RRC's district table. It is in Git because it
is tiny and the loaders always need it, including on the sample data.

## Rules that are easy to get wrong

**District.** `DISTRICT_NO` is an internal RRC code, not the district. District 08 is code
`10`, and code `08` is District 7B. Every module uses the rule in `pipeline/rrc_files.py`: take
`DISTRICT_NAME`, and where it is blank, look it up from `DISTRICT_NO` in the district table.
To read a raw lease or well file in a new module, use `dsv_with_district_sql`.

**Latest complete month.** RRC fills months that operators haven't reported yet with zeros.
`latest_complete_month.py` finds the latest month with at least 95% of the normal number of
producing leases. Normal is the median over the 12 months before the newest 6 months in the
data. Later months get `is_complete = False`. Leave those rows out of forecasts.

**Lease details.** Lease name, operator and field come from the lease's most recent month.
County is the one with the most wells on the lease.

**Wells.** A well is one API number, so a recompleted well counts once.

## Run one step
Each step also runs on its own, for example:

    python -m pipeline.load_production
    python -m pipeline.build_leases
    python -m pipeline.load_prices
    python -m pipeline.data_quality_checks

## Work on the pipeline without the full data
The tests run on the sample in `data/sample/`, so you don't need the RRC dump:

    pytest

After changing a loader, the sample tests should still match `data/sample/production.parquet`
and `data/sample/leases.parquet` exactly. If you have the dump, also compare the full output
from before and after the change. Some cases, such as leases that cross a county line, are
rare in the sample.

## Current limits
- Only District 08 is loaded. `DISTRICT` in `pipeline/rrc_files.py` sets it.
- Only production from January 2015 on is loaded. `START_MONTH` in the same file sets it.
