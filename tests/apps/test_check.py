# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.apps.check`: the pre-flight of a composed run, started as the subprocess a
user runs."""

from __future__ import annotations

from pathlib import Path

import h5py
from tests.support.apps import launch_app


def test_check_writes_the_synthetic_validation_panel_of_a_pretraining_run(
    tmp_path: Path,
) -> None:
    panel = tmp_path / "panel.h5"
    _, completed = launch_app(
        "check",
        [
            "task=train_closure",
            "model=learned_closure_mlp_f",
            "recipe=synthetic",
            "sampling=mhd_meso",
            "++case.equilibrium_closure.F=polynomial",
            "task.population=F",
            "task.train.dataset.valid_num_samples=4",
            "task.train.dataset.batch_size=2",
            f"check_synthetic={panel}",
            "check_yes=true",
        ],
        tmp_path,
        "check",
        "testing/minimal",
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    with h5py.File(panel, "r") as handle:
        assert handle["mesoscopic/dists/Feq"].shape[2] == 4


def test_check_refuses_a_model_that_its_physics_does_not_advect(tmp_path: Path) -> None:
    """The refusal comes from the registry checks that compose runs after validation."""
    _, completed = launch_app(
        "check",
        ["task=simulate", "model=learned_closure_mlp_g", "check_yes=true"],
        tmp_path,
        "check",
        "testing/minimal",
    )

    assert completed.returncode != 0
    assert "the model learns closures for ['G']" in completed.stderr
    assert "which the 'acoustic' physics does not advect" in completed.stderr


def test_check_refuses_a_simulate_case_that_its_group_registers_no_initializer_for(
    tmp_path: Path,
) -> None:
    """The refusal is the loader's own message, at check time and not in the run."""
    _, completed = launch_app(
        "check",
        ["task=simulate", "++case.id=unlisted", "check_yes=true"],
        tmp_path,
        "check",
        "testing/minimal",
    )

    assert completed.returncode != 0
    assert "registers no initializer for case 'unlisted'" in completed.stderr
