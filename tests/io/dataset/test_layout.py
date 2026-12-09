# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/dataset/layout.py`: where a simulation's rollout file lives, the names of
its tier slots, and finding the simulation directory from a file inside one."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from neurde.io.dataset.layout import (
    ROLLOUT_BP,
    ROLLOUT_H5,
    full_tier_rollout_path,
    infer_simulation_dir,
    is_full_tier,
    patch_rollout_path,
    tier_cells,
    tier_key,
    tier_label,
    tier_rollout_path,
)
from tests.support import strategies as st_k
from tests.support.rollout_files import tier_slot


def test_the_backend_names_the_rollout_file() -> None:
    sim = Path("/data/sim")

    assert full_tier_rollout_path(sim, backend="hdf5").name == ROLLOUT_H5
    assert full_tier_rollout_path(sim, backend="adios2").name == ROLLOUT_BP


def test_a_patch_lies_beside_the_tiers_with_a_name_a_rollout_search_skips() -> None:
    sim = Path("/data/sim")

    patch = patch_rollout_path(full_tier_rollout_path(sim, backend="hdf5"))

    assert patch == sim / "patches" / "0" / "patch.h5"
    assert patch.name not in (ROLLOUT_H5, ROLLOUT_BP)
    assert patch_rollout_path(full_tier_rollout_path(sim, backend="adios2"), 3) == (
        sim / "patches" / "3" / "patch.bp"
    )


def test_a_rollout_outside_a_tier_has_its_patches_beside_it() -> None:
    assert patch_rollout_path(Path("/data/run/out.h5")) == Path(
        "/data/run/patches/0/patch.h5"
    )


@pytest.mark.property
@given(grid=st_k.grid_sizes())
def test_a_tier_label_collapses_a_square_2d_grid_and_joins_every_other_axis(
    grid: list[int],
) -> None:
    square_2d = len(grid) == 2 and grid[0] == grid[1]
    expected = str(grid[0]) if square_2d else "-".join(str(n) for n in grid)
    assert tier_label(grid) == expected


@pytest.mark.parametrize(
    ("grid", "label"),
    [
        pytest.param([64, 64], "64", id="square"),
        pytest.param([128, 64], "128-64", id="rectangular"),
        pytest.param([64, 64, 64], "64-64-64", id="cube_keeps_all_axes"),
    ],
)
def test_the_tier_label_of_the_documented_grids(grid: list[int], label: str) -> None:
    assert tier_label(grid) == label


@pytest.mark.parametrize(
    ("spatial", "data_tier", "key"),
    [
        pytest.param([256, 256], None, "256", id="spatial_alone"),
        pytest.param(None, None, "full", id="nothing_stated"),
        pytest.param([512, 512], "full", "full", id="explicit_full_wins"),
        pytest.param([512, 512], "none", "full", id="explicit_none_wins"),
        pytest.param([512, 512], "", "full", id="explicit_empty_wins"),
        pytest.param(None, 64, "64", id="numeric_tier"),
        pytest.param([64, 64], 64, "64", id="numeric_tier_and_matching_spatial"),
    ],
)
def test_the_tier_key_follows_the_data_tier_then_the_spatial_shape(
    spatial: list[int] | None, data_tier: int | str | None, key: str
) -> None:
    assert tier_key(spatial, data_tier=data_tier) == key


@pytest.mark.parametrize(
    ("data_tier", "full"),
    [
        (None, True),
        ("", True),
        ("full", True),
        ("none", True),
        (64, False),
        ("64", False),
    ],
)
def test_only_a_number_names_a_tier_other_than_the_full_one(
    data_tier: int | str | None, full: bool
) -> None:
    assert is_full_tier(data_tier) is full
    assert (tier_cells(data_tier) is None) is full


def test_a_numeric_tier_names_its_cells_per_axis() -> None:
    assert tier_cells("64") == tier_cells(64) == 64


@pytest.mark.property
@given(grid=st_k.grid_sizes())
def test_the_simulation_dir_is_inferred_from_the_tier_rollout_path_of_any_grid(
    grid: list[int],
) -> None:
    sim = Path("/data/neurde/foo")
    assert infer_simulation_dir(tier_rollout_path(sim, grid)) == sim.resolve()


def test_the_tier_rollout_paths_follow_the_documented_layout() -> None:
    """``tiers/<label>/rollout.<ext>`` is the on-disk contract (CLAUDE.md)."""
    sim = Path("/data/neurde/foo")
    assert tier_rollout_path(sim, [64, 64]) == sim / "tiers" / "64" / "rollout.h5"
    assert full_tier_rollout_path(sim) == sim / "tiers" / "full" / "rollout.h5"
    assert (
        full_tier_rollout_path(sim, backend="adios2")
        == sim / "tiers" / "full" / "rollout.bp"
    )


@pytest.mark.parametrize("tier", ["full", 64], ids=["full_slot", "numeric_tier_slot"])
def test_a_rollout_in_a_tier_slot_names_its_simulation_dir(
    tmp_path: Path, tier: str | int
) -> None:
    sim = tmp_path / "neurde" / "exp" / "solver" / "label"
    rollout = tier_slot(sim, tier, [16, 16])
    assert infer_simulation_dir(rollout) == sim.resolve()


def test_a_file_outside_any_simulation_has_no_simulation_dir(tmp_path: Path) -> None:
    orphan = tmp_path / "orphan.h5"
    orphan.touch()
    assert infer_simulation_dir(orphan) is None
