# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.apps.eval` and `neurde.apps.coarse_grain`: what they leave behind for a campaign
to read.

The apps run as the subprocess a user starts (`tests.support.apps.launch_app`), on the
smallest LBM case.
"""

from __future__ import annotations

from pathlib import Path

from neurde.campaigns.common.results import read_run_result
from neurde.io.dataset.layout import tier_key
from neurde.io.dataset.manifest import tier_complete
from neurde.io.dataset.paths import simulation_dir
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.apps import launch_app, run_app

CASE = "testing/minimal"
STEPS = "++case.discretization.temporal.grid=6"


def test_an_evaluation_that_cannot_start_is_a_failed_trial_with_the_reason(
    tmp_path: Path,
) -> None:
    run_dir, process = launch_app(
        "eval",
        ["task=eval", "model=learned_closure_mlp_f", STEPS],
        tmp_path,
        "eval",
        CASE,
    )

    result = read_run_result(run_dir)
    assert process.returncode != 0
    assert result.status == "failed"
    assert result.error is not None
    assert "weights" in result.error
    assert result.metadata["task"] == "eval"


def test_a_coarse_graining_publishes_its_tier_and_reports_completed(
    tmp_path: Path,
) -> None:
    run_app("simulate", [STEPS], tmp_path, "sim", CASE)
    overrides = [STEPS, "task=coarse_grain", "task.targets_spatial=[24,24]"]

    run_dir, process = launch_app("coarse_grain", overrides, tmp_path, "cg", CASE)

    assert process.returncode == 0, process.stderr[-2000:]
    assert read_run_result(run_dir).status == "completed"
    run_cfg = compose_run_config(
        [f"case={CASE}", f"++paths.data_root={tmp_path}", STEPS, "task=coarse_grain"]
    )
    assert tier_complete(simulation_dir(run_cfg), tier_key([24, 24]))


def test_a_coarse_graining_of_a_simulation_that_does_not_exist_is_a_failed_trial(
    tmp_path: Path,
) -> None:
    overrides = [STEPS, "task=coarse_grain", "task.targets_spatial=[24,24]"]

    run_dir, process = launch_app("coarse_grain", overrides, tmp_path, "cg", CASE)

    result = read_run_result(run_dir)
    assert process.returncode != 0
    assert result.status == "failed"
    assert result.error
    assert result.metadata["task"] == "coarse_grain"
