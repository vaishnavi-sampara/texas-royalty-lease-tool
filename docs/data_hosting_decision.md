# Decision Note: Processed Data Hosting & Staging Deployment (Task 31)

## Context
The deployed Streamlit application needs the processed District 08 Parquet tables (`leases.parquet`, `production.parquet`) and EIA monthly spot prices (`prices.csv`). Only `data/sample/` (~0.11 MB) and `data/processed/prices.csv` (~0.01 MB) are committed to Git; the full processed District 08 Parquet files (tens of MB) are intentionally excluded from Git history.

The PRD requires free or low-cost public hosting, fast startup/query performance (< 10 seconds), and zero storage of personal user data.

## Options Considered

| Option | Cost | Limits / Constraints | Pros | Cons |
| :--- | :--- | :--- | :--- | :--- |
| **GitHub Releases (Selected)** | Free | Up to 2 GiB per asset; no public bandwidth cap | Zero extra infrastructure or cloud accounts; public repo needs no auth tokens; immutable versioned tags (`data-v1`, `data-v2`) | Files must be downloaded to container storage on cold boot |
| **Cloud Object Storage (AWS S3 / Cloudflare R2)** | Free tier / low cost | Requires cloud account + billing setup | Supports range reads / DuckDB HTTPFS if data grows very large | Unnecessary operational overhead for tens of MB |
| **Commit Processed Data to Git** | Free | GitHub warns at 50 MiB, blocks at 100 MiB | Zero startup download | Bloats Git history on every monthly data refresh |
| **Git LFS** | Free tier limited | Strict monthly bandwidth quotas | Keeps Git history light | Bandwidth limits can break public Streamlit redeploys |

## Decision
1. **Host processed Parquet files as GitHub Release assets** on the public repository (e.g., tag `data-v1` attaching `leases.parquet`, `production.parquet`, and optionally `prices.csv`).
2. **Download once on startup and cache locally** via `app/data_loader.py`:
   - Reads `TX_ROYALTY_DATA_URL` from environment variables or Streamlit Community Cloud Secrets (e.g., `https://github.com/vaishnavi-sampara/texas-royalty-lease-tool/releases/download/data-v1`).
   - Downloads assets atomically into a URL-hashed temporary cache folder so container restarts or tag upgrades stay clean and duplicate downloads are avoided.
   - Falls back gracefully to local `data/processed/` or bundled `data/sample/` if `TX_ROYALTY_DATA_URL` is unset or unreachable, keeping local development and CI offline-safe.
3. **Deploy staging on Streamlit Community Cloud** from the `staging` branch pointing to `app/main.py` (free tier provides 690 MB–2.7 GB RAM and up to 50 GB ephemeral storage).

## Data Refresh Workflow
1. Run `pipeline/run_pipeline.py` locally to generate updated `leases.parquet`, `production.parquet`, and `prices.csv`.
2. Create a new GitHub Release tag (e.g., `data-v2`) and upload the updated files as release assets.
3. Update `TX_ROYALTY_DATA_URL` in Streamlit Community Cloud **App Settings → Secrets** to the new tag URL and reboot the app.

## When to Revisit This Decision
Migrate from GitHub Releases + full-file startup download to cloud object storage (e.g., Cloudflare R2 / S3) with on-demand DuckDB queries if:
- Statewide Texas expansion pushes total in-memory Parquet footprint close to Streamlit Community Cloud's memory limit, or
- Any individual Parquet table approaches GitHub's 2 GiB per-asset limit.