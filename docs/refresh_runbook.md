# Refresh runbook

How to update the processed tables with a new RRC dump. RRC publishes a new Production Data
Query dump on the last Saturday of each month.

**Check with the team before you refresh.** As of December 16, 2026, the project stays on the
November 10, 2026 snapshot until the methodology milestone, so that everyone's results match.

You need about 20 GB of free disk space: the zip is about 4 GB and the unzipped files about 14 GB.

## 1. Keep the current results
Copy `data/processed/` to a folder outside the repo. You need it to compare in step 6, and
to go back if something is wrong.

## 2. Download the RRC dump
1. Open the [RRC data sets page](https://www.rrc.texas.gov/resource-center/research/data-sets-available-for-download/).
2. Download **Production Data Query Dump** (`PDQ_DSV.zip`).
3. Write down today's date. It isn't stored in the dump, and you need it in step 5.
4. Unzip it and copy these files to `data/raw/`, replacing the old ones:
   - `OG_LEASE_CYCLE_DATA_TABLE.dsv`
   - `OG_WELL_COMPLETION_DATA_TABLE.dsv`
   - `GP_DATE_RANGE_CYCLE_DATA_TABLE.dsv`

Take all the files from the same dump. Mixing dumps gives leases that don't match.

## 3. Check the district table
Copy `GP_DISTRICT_DATA_TABLE.dsv` from the dump to `data/reference/`, then run:

    git diff data/reference

If it shows no changed lines, the table is the same. On Windows, Git may print a warning about
line endings (LF and CRLF) and list the file as modified. That is harmless; `git checkout data/reference`
clears it.

If a district code or name changed, stop and tell the team, because lease keys start with the
district.

## 4. Download the prices
On each EIA page, use the chart's own menu: **Download**, then **Download Data**. It gives a CSV.
Don't use the "Download Data (XLS File)" link; the loader can't read that file. Save the files in
`data/raw/` with these names:
- [WTI spot price](https://www.eia.gov/dnav/pet/hist/rwtcM.htm): `Cushing_OK_WTI_Spot_Price_FOB.csv`
- [Henry Hub spot price](https://www.eia.gov/dnav/ng/hist/rngwhhdm.htm): `Henry_Hub_Natural_Gas_Spot_Price.csv`

The loader looks for the line that starts with `Month,`, so leave the files as downloaded.

## 5. Run the pipeline
Use the download date from step 2:

    python -m pipeline.run_pipeline --rrc-download-date YYYY-MM-DD

It should end with "all passed". If it stops with an error, see the table below.

## 6. Compare with the last run
Compare the new `data/processed/` with the copy from step 1:

- **`vintage.json`:** the extract dates are newer. The latest complete month is the same or
  later, never earlier.
- **Leases and rows:** the numbers the pipeline prints are close to the last run. For
  reference, the dump with extract date 2026-10-20 gave 41,525 leases and 4,054,695 production
  rows, complete through 2026-07.
- **A few leases you know:** look them up and check that older months haven't changed much.
  Small changes are normal, because operators send corrections.

If something looks wrong, put the copy from step 1 back and ask the team before using the new
tables.

## 7. Share the result
- The Parquet files and `vintage.json` are not in Git. Share them the way the team agrees.
- `prices.csv` is in Git, so `git status` shows it as changed. Open a pull request if the team
  wants the new prices in the repo.

## If something goes wrong

| What you see | What to do |
|---|---|
| A file is not found | Check the file name and that it is in `data/raw/` |
| "No District 08 rows ... found" or "No producing District 08 leases" | The lease cycle file is incomplete or the wrong file. Unzip it again. |
| "Could not find 'Month,' header row ..." | The EIA file is the wrong kind. Download the CSV from the chart's menu (step 4). |
| "Expected one row in ..." | The date range file is the wrong file, or RRC changed it |
| "No month reaches 95% ..." or "Need more than 6 months ..." | The lease cycle file is probably incomplete. Unzip it again. |
| "data-quality problem(s) found" | Read the list. Each line names the table and gives examples. Don't use the tables until it is fixed. |
| A column is not found | RRC may have changed the file format. Compare the header line with `data/sample/raw/`. |
