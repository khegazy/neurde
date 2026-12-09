# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/dataset/resolve.py`: which rollout file a dataset reads, from the
``data_tier`` or spatial shape a run asks for and the slots a simulation has on disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from neurde.io.dataset.manifest import publish_slot
from neurde.io.dataset.resolve import (
    read_spatial_shape,
    resolve_dataset_file,
    spatial_resolution_for_tier,
)
from tests.support.rollout_files import tier_slot


@pytest.mark.parametrize(
    ("data_tier", "expected"),
    [("full", [512, 512]), (64, [64, 64])],
    ids=["full_is_the_simulate_grid", "numeric_tier_is_square"],
)
def test_the_spatial_resolution_of_a_tier(
    data_tier: str | int, expected: list[int]
) -> None:
    assert spatial_resolution_for_tier(data_tier, simulate_grid=[512, 512]) == expected


def test_a_rollout_in_the_tier_slot_of_the_data_tier_is_the_one_resolved(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [8, 8])
    tier_slot(sim, 4, [4, 4])
    assert resolve_dataset_file(sim, data_tier=4) == "tiers/4/rollout.h5"


def test_no_data_tier_resolves_the_full_slot(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [8, 8])
    assert resolve_dataset_file(sim) == "tiers/full/rollout.h5"


def test_a_spatial_shape_never_falls_back_to_the_full_slot(tmp_path: Path) -> None:
    """
    Regression: compose maps ``data_tier=N`` to ``spatial_resolution`` only; the
    resolver still picks ``tiers/N`` when the manifest lists nothing but ``full``.
    """
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [8, 8])
    tier_slot(sim, 4, [4, 4])
    publish_slot(sim, "full")
    assert resolve_dataset_file(sim, spatial_resolution=[4, 4]) == "tiers/4/rollout.h5"


@pytest.mark.parametrize("data_tier", ["full", "none", ""])
def test_an_explicit_full_tier_resolves_the_full_slot_whatever_the_shape(
    tmp_path: Path, data_tier: str
) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [8, 8])
    assert (
        resolve_dataset_file(sim, data_tier=data_tier, spatial_resolution=[4, 4])
        == "tiers/full/rollout.h5"
    )


@pytest.mark.parametrize(
    "request_kwargs",
    [
        pytest.param({"spatial_resolution": [4, 4]}, id="spatial_resolution"),
        pytest.param({"data_tier": 32}, id="data_tier"),
    ],
)
def test_a_tier_that_was_never_written_is_refused(
    tmp_path: Path, request_kwargs: dict[str, Any]
) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [8, 8])
    with pytest.raises(FileNotFoundError, match="No dataset"):
        resolve_dataset_file(sim, **request_kwargs)


def test_the_adios2_slot_is_preferred_when_the_backend_is_adios2(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, 4, [4, 4])
    tier_slot(sim, 4, [4, 4], backend="adios2")
    rel = resolve_dataset_file(sim, data_tier=4, preferred_backend="adios2")
    assert rel == "tiers/4/rollout.bp"


def test_the_spatial_shape_is_the_grid_the_file_stamps(tmp_path: Path) -> None:
    path = tier_slot(tmp_path / "sim", 4, [4, 6])
    assert read_spatial_shape(path) == (4, 6)
