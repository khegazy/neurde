# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.apps.simulate`: what the app leaves behind for a sweep to read.

The app runs as the subprocess a user starts (`tests.support.apps.launch_app`), on the
smallest LBM case, with nothing saved: the result file is written whether or not the
rollout is.
"""

from __future__ import annotations

import time
from pathlib import Path

from neurde.campaigns.common.results import read_run_result
from tests.support.apps import launch_app

CASE = "testing/minimal"
NO_DATA = "io.save_results=false"
# A monopole this strong drives the density non-finite within a few dozen steps.
BLOW_UP = (
    "++case.physics.forcing_term.sources=[{type: monopole, control_id: monopole, "
    "position: [24, 24], amplitude: 5.0, width: 3.0, "
    "drive: {gain: {type: sinusoid, omega: 0.08, ramp_periods: 1.0}}}]"
)


def test_a_completed_simulation_reports_its_steps(tmp_path: Path) -> None:
    run_dir, process = launch_app(
        "simulate",
        ["++case.discretization.temporal.grid=6", NO_DATA],
        tmp_path,
        "ok",
        CASE,
    )

    result = read_run_result(run_dir)
    assert process.returncode == 0
    assert result.status == "completed"
    assert result.objective == 6.0
    assert result.objective_metric == "accepted_steps"
    assert result.metrics["stop_reason"] == "completed"
    assert result.metrics["accepted_steps"] == 6
    assert result.metrics["rejects"] == 0
    assert result.error is None
    assert not list(tmp_path.glob("**/*.h5"))


def test_a_diverged_simulation_is_a_failed_trial_that_keeps_its_step_count(
    tmp_path: Path,
) -> None:
    run_dir, process = launch_app(
        "simulate",
        ["++case.discretization.temporal.grid=400", NO_DATA, BLOW_UP],
        tmp_path,
        "diverged",
        CASE,
    )

    result = read_run_result(run_dir)
    assert process.returncode == 1
    assert result.status == "failed"
    assert str(result.metrics["stop_reason"]).startswith("solver_stopped")
    accepted = result.metrics["accepted_steps"]
    assert isinstance(accepted, int)
    assert 0 < accepted < 400
    assert result.objective == float(accepted)
    assert result.error is not None
    assert "rollout aborted" in result.error


def test_a_simulation_that_a_shutdown_request_stopped_is_interrupted_and_not_completed(
    tmp_path: Path,
) -> None:
    """The job is inside the margin before its end time: the rollout stops after a
    step or two and a continuation job goes on from it. A rollout that saves nothing
    has no checkpoint to go on from, so it ignores the request."""
    run_dir, process = launch_app(
        "simulate",
        ["++case.discretization.temporal.grid=2000", "io.save_results=true"],
        tmp_path,
        "walltime",
        CASE,
        env={"SLURM_JOB_END_TIME": str(int(time.time()) + 30)},
    )

    result = read_run_result(run_dir)
    assert process.returncode == 0, process.stderr[-2000:]
    assert (result.status, result.is_final) == ("interrupted", False)
    assert result.metrics["stop_reason"] == "shutdown"
    assert 0 <= int(result.metrics["accepted_steps"] or 0) < 2000
