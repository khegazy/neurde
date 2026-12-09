# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.apps.train`: what the app leaves behind for a campaign to read.

The app runs as the subprocess a user starts (`tests.support.apps.launch_app`), on the
smallest LBM case. A job inside the margin before its end time is the job that Slurm is
about to stop: its trainer saves a checkpoint and returns, and a continuation job goes
on from it.
"""

from __future__ import annotations

import time
from pathlib import Path

from neurde.campaigns.common.results import read_run_result
from tests.support.apps import launch_app, run_app

CASE = "testing/minimal"
STEPS = "++case.discretization.temporal.grid=40"
TRAIN = [
    STEPS,
    "task=train_closure",
    "task.population=F",
    "model=learned_closure_mlp_f",
    "task.train.loop.epochs=1",
]


def test_a_training_that_a_shutdown_request_stopped_is_interrupted_not_completed(
    tmp_path: Path,
) -> None:
    run_app("simulate", [STEPS], tmp_path, "sim", CASE)

    run_dir, process = launch_app(
        "train",
        TRAIN,
        tmp_path,
        "walltime",
        CASE,
        env={"SLURM_JOB_END_TIME": str(int(time.time()) + 30)},
    )

    result = read_run_result(run_dir)
    assert process.returncode == 0, process.stderr[-2000:]
    assert (result.status, result.is_final) == ("interrupted", False)
    assert "interrupted" not in result.metrics
    assert list(run_dir.glob("**/*.pt"))


def test_a_training_that_ran_all_its_epochs_is_completed(tmp_path: Path) -> None:
    run_app("simulate", [STEPS], tmp_path, "sim", CASE)

    run_dir, process = launch_app("train", TRAIN, tmp_path, "finished", CASE)

    result = read_run_result(run_dir)
    assert process.returncode == 0, process.stderr[-2000:]
    assert (result.status, result.is_final) == ("completed", True)
    assert "interrupted" not in result.metrics
