# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/files.py`: where the data of one simulation goes.

The files are named from the run config, a run that saves nothing has no checkpoints,
and the manifest names the rollout file only once it is on disk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.run_models import NeurdeRunConfig
from neurde.context.identity import Identity
from neurde.io.dataset.manifest import load_manifest
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.files import SimulationFiles
from tests.support.assertions import present
from tests.support.cases import compose_case, set_spatial_grid
from tests.support.solvers import CPU

RANK_0 = make_process_config(device=CPU, rank=0, world_size=1, is_distributed=False)


@pytest.fixture
def run_cfg(tmp_path: Path) -> NeurdeRunConfig:
    """The smallest case, saving its results under *tmp_path*."""
    return compose_case(
        "testing/minimal", [f"paths.data_root={tmp_path}", "io.save_results=true"]
    )


def test_a_run_that_saves_files_its_data_in_the_directory_its_identity_names(
    run_cfg: NeurdeRunConfig,
) -> None:
    files = SimulationFiles.of(run_cfg, RANK_0)

    assert files.saves
    assert files.directory.name == Identity.from_run(run_cfg).key == files.identity_key
    assert files.rollout.is_relative_to(files.directory)
    assert present(files.checkpoints).directory.parent == files.directory
    assert present(files.checkpoints).rank == 0


def test_the_directories_exist_once_a_run_that_saves_ensures_them(
    run_cfg: NeurdeRunConfig,
) -> None:
    files = SimulationFiles.of(run_cfg, RANK_0)
    assert not files.directory.exists()

    files.ensure()

    assert files.rollout.parent.is_dir()
    assert present(files.checkpoints).directory.is_dir()


def test_a_run_that_saves_nothing_has_no_checkpoints_and_makes_no_directory(
    run_cfg: NeurdeRunConfig,
) -> None:
    run_cfg.io.save_results = False
    files = SimulationFiles.of(run_cfg, RANK_0)

    files.ensure()

    assert not files.saves
    assert files.checkpoints is None
    assert not files.directory.exists()


def test_the_manifest_names_the_rollout_only_once_it_is_on_disk(
    run_cfg: NeurdeRunConfig,
) -> None:
    files = SimulationFiles.of(run_cfg, RANK_0)
    files.ensure()

    assert not files.publish()
    assert load_manifest(files.directory) is None

    files.rollout.write_bytes(b"")

    assert files.publish()
    manifest = present(load_manifest(files.directory))
    assert manifest.identity_key == files.identity_key
    assert manifest.simulation_name == "testing/minimal"


def test_a_run_changed_after_compose_does_not_get_the_directory_it_was_named_for(
    run_cfg: NeurdeRunConfig,
) -> None:
    set_spatial_grid(run_cfg.simulation.discretization, [32, 32])

    with pytest.raises(ValueError, match="changed after it was composed"):
        SimulationFiles.of(run_cfg, RANK_0)
