# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.data.coarse_graining.from_run import coarse_grain_config_for_run
from neurde.io.dataset.layout import full_tier_rollout_path
from neurde.io.dataset.paths import simulation_dir
from tests.support.cases import coarse_task, compose_case
from tests.support.datasets import tier_output_path


def test_coarse_grain_config_for_run_paths(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "taylor_green_vortex/Re-50k_Ma-1en1", [f"paths.data_root={tmp_path}"]
    )
    input_file = tmp_path / "full.h5"
    with h5py.File(input_file, "w") as handle:
        handle.create_dataset("F", data=np.zeros((1, 9, 4, 32, 32)))
    config = coarse_grain_config_for_run(run_cfg, [64, 64], input_file=input_file)
    assert config.use_tier_layout
    assert config.output_file_path == tier_output_path(run_cfg, [64, 64])
    assert config.targets_spatial == [64, 64]


def test_coarse_grain_task_profile_sets_target_tier(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "taylor_green_vortex/Re-50k_Ma-1en1",
        ["data_tier=64", f"paths.data_root={tmp_path}"],
        task="coarse_grain",
    )
    input_file = tmp_path / "full.h5"
    with h5py.File(input_file, "w") as handle:
        handle.create_dataset("F", data=np.zeros((1, 9, 4, 128, 128)))

    config = coarse_grain_config_for_run(run_cfg, input_file=input_file)

    assert run_cfg.task.name == "coarse_grain"
    assert coarse_task(run_cfg).targets_spatial == [64, 64]
    assert config.targets_spatial == [64, 64]
    assert config.io.backend == run_cfg.io.backend
    assert config.output_file_path == tier_output_path(run_cfg, [64, 64])


@pytest.mark.parametrize("tier,expected", [(128, [128, 128]), (64, [64, 64])])
def test_doubly_periodic_coarse_tier_uses_full_source_by_default(
    tmp_path: Path,
    tier: int,
    expected: list[int],
) -> None:
    run_cfg = compose_case(
        "doubly_periodic/shear_layer",
        [f"data_tier={tier}", f"paths.data_root={tmp_path}"],
        task="coarse_grain",
    )
    input_file = full_tier_rollout_path(simulation_dir(run_cfg))
    input_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(input_file, "w") as handle:
        handle.create_dataset("F", data=np.zeros((1, 9, 4, 512, 512)))

    config = coarse_grain_config_for_run(run_cfg)

    assert coarse_task(run_cfg).source_tier == "full"
    assert coarse_task(run_cfg).targets_spatial == expected
    # Both come from the case's ``coarse_grain:`` block, which pins the
    # threaded Dask scheduler for this 512^2 doubly-periodic run.
    assert coarse_task(run_cfg).skip_existing is True
    assert coarse_task(run_cfg).scheduler == "threads"
    assert config.input_file == input_file
    assert config.output_file_path == tier_output_path(run_cfg, expected)


def test_coarse_grain_source_tier_can_select_existing_tier(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "doubly_periodic/shear_layer",
        ["data_tier=64", "task.source_tier=128", f"paths.data_root={tmp_path}"],
        task="coarse_grain",
    )
    source_file = tier_output_path(run_cfg, [128, 128])
    source_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source_file, "w") as handle:
        handle.create_dataset("F", data=np.zeros((1, 9, 4, 128, 128)))

    config = coarse_grain_config_for_run(run_cfg)

    assert coarse_task(run_cfg).source_tier == 128
    assert config.targets_spatial == [64, 64]
    assert config.input_file == source_file
    assert config.output_file_path == tier_output_path(run_cfg, [64, 64])


def test_coarse_grain_task_direct_overrides(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "doubly_periodic/shear_layer",
        [
            "task.targets_spatial=[128,128]",
            "task.temporal_factor=2",
            "task.scheduler=threads",
            "task.filter=box",
            "io.backend=adios2",
            f"paths.data_root={tmp_path}",
        ],
        task="coarse_grain",
    )
    input_file = tmp_path / "full.bp"
    input_file.mkdir()

    config = coarse_grain_config_for_run(run_cfg, input_file=input_file)

    assert config.targets_spatial == [128, 128]
    assert config.temporal_factor == 2
    assert config.scheduler == "threads"
    assert config.filter == "box"
    assert config.skip_existing is True
    assert config.io.backend == "adios2"
    assert config.output_file_path.name == "rollout.bp"
