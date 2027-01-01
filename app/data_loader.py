"""Data hosting and startup download helper for the Streamlit app.

Resolution order:
1. Remote GitHub Release (when TX_ROYALTY_DATA_URL is set in env or st.secrets)
2. Local processed Parquet files in data/processed/ (if present on disk)
3. Bundled sample data in data/sample/ (default for local dev and CI)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_DIR = REPO_ROOT / "data" / "sample"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_CACHE_ROOT = Path(tempfile.gettempdir()) / "tx_royalty_data_cache"

DATA_URL_ENV_VAR = "TX_ROYALTY_DATA_URL"
REQUIRED_RELEASE_FILES = ("leases.parquet", "production.parquet")
OPTIONAL_PRICES_FILE = "prices.csv"


@dataclass(frozen=True)
class DataPaths:
    """Resolved file paths and metadata for the active app dataset."""

    leases_path: Path
    production_path: Path
    prices_path: Path
    source: str  # "release", "local_processed", or "sample"
    warning: str | None = None


def get_configured_data_url() -> str | None:
    """Return TX_ROYALTY_DATA_URL from environment variables or Streamlit secrets."""
    env_url = os.environ.get(DATA_URL_ENV_VAR, "").strip()
    if env_url:
        return env_url.rstrip("/")

    try:
        import streamlit as st

        secret_url = str(st.secrets.get(DATA_URL_ENV_VAR, "")).strip()
        if secret_url:
            return secret_url.rstrip("/")
    except Exception:
        # Running outside Streamlit or no secrets.toml configured.
        pass

    return None


def _cache_dir_for_url(base_url: str, cache_root: Path) -> Path:
    digest = hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:12]
    return cache_root / digest


def download_asset(url: str, dest_path: Path, timeout: float = 30.0) -> Path:
    """Download a single file atomically into dest_path unless already cached."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        with urlopen(url, timeout=timeout) as response, tmp_path.open("wb") as out_file:
            shutil.copyfileobj(response, out_file)
        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded empty file from {url}")
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def _resolve_local_paths(
    processed_dir: Path,
    sample_dir: Path,
    warning: str | None = None,
) -> DataPaths:
    prices_path = processed_dir / OPTIONAL_PRICES_FILE
    proc_leases = processed_dir / "leases.parquet"
    proc_prod = processed_dir / "production.parquet"

    if proc_leases.exists() and proc_prod.exists():
        return DataPaths(
            leases_path=proc_leases,
            production_path=proc_prod,
            prices_path=prices_path,
            source="local_processed",
            warning=warning,
        )

    return DataPaths(
        leases_path=sample_dir / "leases.parquet",
        production_path=sample_dir / "production.parquet",
        prices_path=prices_path,
        source="sample",
        warning=warning,
    )


def resolve_data_paths(
    base_url: str | None = None,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    sample_dir: Path = DEFAULT_SAMPLE_DIR,
    timeout: float = 30.0,
) -> DataPaths:
    """Resolve dataset paths, downloading from a GitHub Release when base_url is set."""
    if not base_url:
        return _resolve_local_paths(processed_dir=processed_dir, sample_dir=sample_dir)

    clean_url = base_url.rstrip("/")
    target_dir = _cache_dir_for_url(clean_url, cache_root)

    try:
        leases_path = download_asset(
            f"{clean_url}/leases.parquet", target_dir / "leases.parquet", timeout=timeout
        )
        production_path = download_asset(
            f"{clean_url}/production.parquet", target_dir / "production.parquet", timeout=timeout
        )
    except (URLError, OSError, ValueError) as exc:
        return _resolve_local_paths(
            processed_dir=processed_dir,
            sample_dir=sample_dir,
            warning=f"Could not download release data ({exc}). Falling back to local data.",
        )

    # prices.csv is optional in the release because data/processed/prices.csv is tracked in Git.
    prices_path = processed_dir / OPTIONAL_PRICES_FILE
    try:
        prices_path = download_asset(
            f"{clean_url}/{OPTIONAL_PRICES_FILE}",
            target_dir / OPTIONAL_PRICES_FILE,
            timeout=timeout,
        )
    except (URLError, OSError, ValueError):
        pass

    return DataPaths(
        leases_path=leases_path,
        production_path=production_path,
        prices_path=prices_path,
        source="release",
    )