"""Tests for startup data resolution, GitHub Release downloads, and caching."""

import io
from pathlib import Path
from urllib.error import URLError

import pytest

from app import data_loader


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _seed_sample_dir(root: Path) -> tuple[Path, Path]:
    processed_dir = root / "processed"
    sample_dir = root / "sample"
    processed_dir.mkdir(parents=True)
    sample_dir.mkdir(parents=True)
    (sample_dir / "leases.parquet").write_bytes(b"sample-leases")
    (sample_dir / "production.parquet").write_bytes(b"sample-prod")
    (processed_dir / "prices.csv").write_text("year_month,wti_usd_bbl,henry_hub_usd_mmbtu\n")
    return processed_dir, sample_dir


def test_falls_back_to_sample_when_no_url_and_no_local_processed(tmp_path: Path) -> None:
    processed_dir, sample_dir = _seed_sample_dir(tmp_path)

    paths = data_loader.resolve_data_paths(
        base_url=None,
        cache_root=tmp_path / "cache",
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )

    assert paths.source == "sample"
    assert paths.leases_path == sample_dir / "leases.parquet"
    assert paths.production_path == sample_dir / "production.parquet"
    assert paths.warning is None


def test_uses_local_processed_when_present_and_no_url(tmp_path: Path) -> None:
    processed_dir, sample_dir = _seed_sample_dir(tmp_path)
    (processed_dir / "leases.parquet").write_bytes(b"proc-leases")
    (processed_dir / "production.parquet").write_bytes(b"proc-prod")

    paths = data_loader.resolve_data_paths(
        base_url=None,
        cache_root=tmp_path / "cache",
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )

    assert paths.source == "local_processed"
    assert paths.leases_path == processed_dir / "leases.parquet"
    assert paths.production_path == processed_dir / "production.parquet"


def test_downloads_release_assets_once_and_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed_dir, sample_dir = _seed_sample_dir(tmp_path)
    calls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 30.0):
        calls.append(url)
        if url.endswith("prices.csv"):
            raise URLError("optional prices not in release")
        return _FakeResponse(f"payload:{url}".encode("utf-8"))

    monkeypatch.setattr(data_loader, "urlopen", fake_urlopen)
    base_url = "https://github.com/example/tx-royalty-tool/releases/download/data-v1"

    first = data_loader.resolve_data_paths(
        base_url=base_url,
        cache_root=tmp_path / "cache",
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )
    assert first.source == "release"
    assert first.leases_path.read_bytes().startswith(b"payload:")
    assert first.production_path.read_bytes().startswith(b"payload:")
    assert first.prices_path == processed_dir / "prices.csv"
    assert len(calls) == 3

    # Second call reuses cached Parquet files without re-downloading them
    calls.clear()
    second = data_loader.resolve_data_paths(
        base_url=base_url,
        cache_root=tmp_path / "cache",
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )
    assert second.source == "release"
    assert second.leases_path == first.leases_path
    assert all(url.endswith("prices.csv") for url in calls)


def test_new_release_tag_uses_separate_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed_dir, sample_dir = _seed_sample_dir(tmp_path)

    def fake_urlopen(url: str, timeout: float = 30.0):
        return _FakeResponse(f"bytes:{url}".encode("utf-8"))

    monkeypatch.setattr(data_loader, "urlopen", fake_urlopen)
    cache_root = tmp_path / "cache"

    v1 = data_loader.resolve_data_paths(
        base_url="https://example.com/releases/download/data-v1",
        cache_root=cache_root,
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )
    v2 = data_loader.resolve_data_paths(
        base_url="https://example.com/releases/download/data-v2",
        cache_root=cache_root,
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )

    assert v1.leases_path.parent != v2.leases_path.parent
    assert v1.leases_path.read_bytes() != v2.leases_path.read_bytes()


def test_download_failure_falls_back_cleanly_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed_dir, sample_dir = _seed_sample_dir(tmp_path)

    def failing_urlopen(url: str, timeout: float = 30.0):
        raise URLError("network unreachable")

    monkeypatch.setattr(data_loader, "urlopen", failing_urlopen)

    paths = data_loader.resolve_data_paths(
        base_url="https://example.com/releases/download/data-v1",
        cache_root=tmp_path / "cache",
        processed_dir=processed_dir,
        sample_dir=sample_dir,
    )

    assert paths.source == "sample"
    assert paths.warning is not None
    assert "Falling back to local data" in paths.warning