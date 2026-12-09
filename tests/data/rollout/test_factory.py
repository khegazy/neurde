# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Finding the rollout a dataset reads: `neurde/data/rollout/factory.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.data.rollout.factory import get_dataset
from neurde.io.dataset.resolve import resolve_dataset_file
from tests.support.rollout_files import tier_slot


@pytest.mark.parametrize(
    "tiers",
    [(64,), ("full", 64)],
    ids=["only-the-tier", "tier-beside-full"],
)
def test_a_data_tier_resolves_to_its_rollout_in_the_tiers_layout(
    tmp_path: Path, tiers: tuple[str | int, ...]
) -> None:
    simulation_dir = tmp_path / "sim-a"
    for tier in tiers:
        tier_slot(simulation_dir, tier, (64, 64) if tier == 64 else (128, 128))

    relative = resolve_dataset_file(simulation_dir, data_tier=64)

    assert relative.replace("\\", "/") == "tiers/64/rollout.h5"


def test_get_dataset_reads_the_tier_it_is_asked_for(tmp_path: Path) -> None:
    simulation_dir = tmp_path / "sim-a"
    tier_slot(simulation_dir, "full", (32, 32))
    tier_slot(simulation_dir, 16, (16, 16))

    dataset = get_dataset(
        data_root=str(tmp_path),
        data_range=(0, 1),
        simulation="sim-a",
        data_tier=16,
        is_train=True,
        model_type="solver",
        input_observables=["density"],
        target_observables=["density"],
    )

    assert dataset.file_path == simulation_dir / "tiers" / "16" / "rollout.h5"
    assert dataset.spatial_shape == (16, 16)


def test_a_file_name_that_is_not_on_disk_is_refused(tmp_path: Path) -> None:
    tier_slot(tmp_path / "sim-a", "full", (8, 8))

    with pytest.raises(FileNotFoundError, match="Resolved dataset not found"):
        get_dataset(
            data_root=str(tmp_path),
            data_range=(0, 1),
            simulation="sim-a",
            file_name="missing.h5",
            is_train=True,
            model_type="solver",
        )


def test_a_missing_simulation_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Simulation directory not found"):
        get_dataset(
            data_root=str(tmp_path),
            data_range=(0, 1),
            simulation="sim-a",
            is_train=True,
            model_type="solver",
        )


def test_a_key_that_nothing_reads_is_refused_with_the_keys_that_are_read(
    tmp_path: Path,
) -> None:
    tier_slot(tmp_path / "sim-a", "full", (8, 8))

    with pytest.raises(
        ValueError, match=r"Unknown dataset key\(s\) \['input_dist'\]"
    ) as e:
        get_dataset(
            data_root=str(tmp_path),
            data_range=(0, 1),
            simulation="sim-a",
            is_train=True,
            model_type="solver",
            input_dist=["f"],
        )

    assert "input_dists" in str(e.value)


def test_a_dataset_path_outside_the_data_root_names_both_paths(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tier_slot(tmp_path / "elsewhere" / "sim-a", "full", (8, 8))

    with pytest.raises(ValueError, match="outside the data root") as e:
        get_dataset(
            data_root=str(root),
            data_range=(0, 1),
            dataset_path=str(outside),
            is_train=True,
            model_type="solver",
        )

    assert str(outside.resolve()) in str(e.value)
    assert str(root.resolve()) in str(e.value)


def test_an_explicit_file_outside_its_simulation_directory_names_both_paths(
    tmp_path: Path,
) -> None:
    simulation_dir = tmp_path / "sim-a"
    simulation_dir.mkdir()
    other = tier_slot(tmp_path / "sim-b", "full", (8, 8))

    with pytest.raises(ValueError, match="outside the simulation directory") as e:
        resolve_dataset_file(simulation_dir, explicit_path=other)

    assert str(other.resolve()) in str(e.value)
    assert str(simulation_dir.resolve()) in str(e.value)
