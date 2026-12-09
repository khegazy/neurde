# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/walltime.py`: the wall-clock budget of a Slurm rollout.

Slurm is an external system, so its remaining time is the blessed fake
`tests.support.externals.slurm_remaining_seconds`; the solver the guard reads is
real.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from neurde.simulation.lifecycle import should_preempt_rollout_for_walltime
from neurde.simulation.walltime import format_wall_duration, remaining_slurm_seconds
from tests.support.externals import slurm_remaining_seconds
from tests.support.rollout_files import written_rollout
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal"
GRID = "case.discretization.spatial.grid=[4,4]"


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(1.0, "1.0s"), (72.6, "1m 13s"), (3600, "1h"), (17816.5, "4h 56m 56s")],
)
def test_a_wall_duration_is_written_in_its_largest_units(
    seconds: float, text: str
) -> None:
    assert format_wall_duration(seconds) == text


def test_without_slurm_there_is_no_remaining_time_and_no_preempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    solver = fresh_solver_for(CASE, GRID)

    assert remaining_slurm_seconds() is None
    assert not should_preempt_rollout_for_walltime(solver, 5)


def test_the_remaining_time_is_the_slurm_end_time_less_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(time.time()) + 600))

    remaining = remaining_slurm_seconds()

    assert remaining is not None
    assert 590.0 <= remaining <= 601.0


def test_an_unreadable_slurm_end_time_is_no_end_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_END_TIME", "soon")

    assert remaining_slurm_seconds() is None


@pytest.mark.parametrize(
    ("seconds", "preempt"), [(0.0, True), (1.0e9, False)], ids=["expired", "far_off"]
)
def test_a_rollout_is_preempted_only_when_the_allocation_is_nearly_over(
    monkeypatch: pytest.MonkeyPatch, seconds: float, preempt: bool
) -> None:
    slurm_remaining_seconds(monkeypatch, seconds)
    solver = fresh_solver_for(CASE, GRID)

    assert should_preempt_rollout_for_walltime(solver, 5) is preempt


def test_a_run_that_turns_walltime_preemption_off_is_never_preempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slurm_remaining_seconds(monkeypatch, 0.0)
    solver = fresh_solver_for(CASE, GRID, "++io.async_drain.walltime_preempt=false")

    assert not should_preempt_rollout_for_walltime(solver, 5)


@pytest.mark.parametrize(
    "backend",
    [
        "hdf5",
        "adios2",
    ],
)
def test_a_rollout_reads_the_drain_estimate_of_the_writer_its_backend_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: str
) -> None:
    """
    The guard asks the active backend's writer how long its queue takes to drain:

    on a real rollout every guard reading completes and a far-off deadline preempts
    nothing.
    """
    readings = slurm_remaining_seconds(monkeypatch, 1.0e9)

    rollout = written_rollout(
        CASE,
        GRID,
        tmp_path=tmp_path,
        steps=3,
        backend=backend,
        io={"async_writer": backend == "hdf5"},
    )

    assert readings
    assert rollout.exists()


@pytest.mark.parametrize(
    ("seconds", "preempt"), [(100.0, True), (300.0, False)], ids=["inside", "outside"]
)
def test_the_margin_alone_is_the_headroom_beyond_the_drain_and_a_step(
    monkeypatch: pytest.MonkeyPatch, seconds: float, preempt: bool
) -> None:
    """The margin is 240 s: 300 s left is more than it, 100 s is less."""
    slurm_remaining_seconds(monkeypatch, seconds)
    solver = fresh_solver_for(CASE, GRID)

    assert should_preempt_rollout_for_walltime(solver, 5) is preempt
