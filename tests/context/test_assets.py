# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/assets.py`: the cache of a case's external files.

The fetch is the real one over ``file://`` urls into a private cache directory.
"""

from __future__ import annotations

from pathlib import Path
from urllib.error import URLError

import pytest
from neurde.config.components.assets import AssetSpec
from neurde.context.assets import CACHE_DIR_ENV, OFFLINE_ENV, cache_root, fetch
from tests.support.assets import asset_spec_for
from tests.support.externals import single_rank_process_group

PAYLOAD = b"marmousi-like bytes\n" * 1000


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private cache, online."""
    directory = tmp_path / "cache"
    monkeypatch.setenv(CACHE_DIR_ENV, str(directory))
    monkeypatch.delenv(OFFLINE_ENV, raising=False)
    return directory


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "served" / "model.bin"
    path.parent.mkdir()
    path.write_bytes(PAYLOAD)
    return path


def test_an_asset_is_downloaded_into_the_cache_under_its_checksum(
    cache: Path, source: Path
) -> None:
    spec = asset_spec_for(source)

    path = fetch(spec)

    assert path == cache / "assets" / spec.sha256[:16] / "model.bin"
    assert path.read_bytes() == PAYLOAD


def test_a_cached_asset_is_not_downloaded_again(cache: Path, source: Path) -> None:
    spec = asset_spec_for(source)
    first = fetch(spec)
    source.unlink()

    assert fetch(spec) == first


def test_a_gzip_asset_is_cached_decompressed_and_checked_compressed(
    cache: Path, source: Path
) -> None:
    spec = asset_spec_for(source, compressed=True)

    path = fetch(spec)

    assert path.name == "model.bin"
    assert path.read_bytes() == PAYLOAD
    assert spec.sha256 != asset_spec_for(source).sha256


def test_a_download_with_the_wrong_checksum_is_refused_and_leaves_nothing(
    cache: Path, source: Path
) -> None:
    good = asset_spec_for(source)
    wrong = AssetSpec(
        url=good.url, sha256="0" * 64, compression=None, citation=good.citation
    )

    with pytest.raises(ValueError, match="SHA-256"):
        fetch(wrong)

    assert [p for p in cache.rglob("*") if p.is_file()] == []


def test_an_unreachable_url_leaves_nothing(cache: Path, source: Path) -> None:
    spec = asset_spec_for(source)
    source.unlink()

    with pytest.raises(URLError):
        fetch(spec)

    assert [p for p in cache.rglob("*") if p.is_file()] == []


def test_offline_mode_serves_the_cache_and_refuses_a_download(
    cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = asset_spec_for(source)
    monkeypatch.setenv(OFFLINE_ENV, "1")

    with pytest.raises(FileNotFoundError, match=OFFLINE_ENV):
        fetch(spec)

    monkeypatch.delenv(OFFLINE_ENV)
    cached = fetch(spec)
    monkeypatch.setenv(OFFLINE_ENV, "1")

    assert fetch(spec) == cached


def test_an_offline_switch_set_to_zero_allows_a_download(
    cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = asset_spec_for(source)
    monkeypatch.setenv(OFFLINE_ENV, "0")

    assert fetch(spec).read_bytes() == PAYLOAD


def test_an_asset_is_fetched_under_a_process_group(cache: Path, source: Path) -> None:
    spec = asset_spec_for(source)

    with single_rank_process_group():
        path = fetch(spec)

    assert path.read_bytes() == PAYLOAD


def test_the_cache_root_is_the_override_then_the_xdg_cache_then_the_home_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    assert cache_root() == tmp_path / "home" / ".cache" / "neurde"

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_root() == tmp_path / "xdg" / "neurde"

    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "chosen"))
    assert cache_root() == tmp_path / "chosen"
