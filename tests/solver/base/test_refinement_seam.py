# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/kinetic_solver.py`: the seam a refined patch steps through.

A solver that carries a refinement takes its trials from it, and the loop that retries a
refused one is still the solver's, consulting the refinement about refusals; a solver
that carries none steps as it always did.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.protocols import StatisticsOwner
from neurde.simulation.rollout_control import RolloutControl
from neurde.solver.base.protocols import ComponentState
from neurde.solver.base.rollout import RolloutBounds
from neurde.solver.lbm.solver import LBMSolver
from tests.support.solvers import fresh_solver_for, rollout_clock


@dataclass
class Scripted:
    """A refinement that refuses its first *refusals* trials."""

    fields: Fields
    refusals: int = 0
    stop_after: int | None = None
    calls: list[float | None] = field(default_factory=list)
    refused: list[int] = field(default_factory=list)
    logged: list[int] = field(default_factory=list)

    def trial(self, fields: Fields, *, time_left: float | None) -> tuple[bool, Fields]:
        del fields
        self.calls.append(time_left)
        return len(self.calls) > self.refusals, self.fields

    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        self.refused.append(consecutive_fails)
        stop = self.stop_after is not None and consecutive_fails >= self.stop_after
        return stop, "solver_stopped:scripted" if stop else None

    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        del t, accepted_steps
        self.logged.append(fail_index)

    def seed(self, fields: Fields, *, resume: bool) -> None:
        del fields, resume

    def states(self) -> dict[str, ComponentState]:
        return {}

    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        return {}

    def enter_solver_units(self) -> None:
        pass

    def leave_solver_units(self) -> None:
        pass

    def begin_recording(
        self,
        control: RolloutControl,
        bounds: RolloutBounds,
        output_device: torch.device,
    ) -> None:
        pass

    def record_step(self, accepted_step: int, record_length: int) -> None:
        pass

    def end_recording(self) -> None:
        pass

    def abort_recording(self) -> None:
        pass


def refined(
    refusals: int = 0, stop_after: int | None = None
) -> tuple[LBMSolver, Scripted, Fields]:
    solver = fresh_solver_for("testing/minimal_weakly")
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    fields = rollout_clock(solver, accepted_steps=3)
    scripted = Scripted(fields, refusals=refusals, stop_after=stop_after)
    solver.refinement = scripted
    return solver, scripted, fields


def test_a_solver_without_a_refinement_carries_none() -> None:
    solver = kinetic_solver_of(fresh_solver_for("testing/minimal_weakly"))

    assert solver.refinement is None


def test_the_trial_of_a_refined_solver_is_the_refinements() -> None:
    solver, scripted, fields = refined()

    result = solver.step(fields)

    assert result.accepted
    assert result.fields is scripted.fields
    assert result.dt == fields.observables["dt"]
    assert scripted.calls == [None]


def test_a_refused_composite_trial_is_retried_and_asked_about() -> None:
    solver, scripted, fields = refined(refusals=2)

    result = solver.step(fields)

    assert result.accepted
    assert result.rejects == 2
    assert len(scripted.calls) == 3
    assert scripted.refused == [1, 2]
    assert scripted.logged == [1, 2]


def test_the_refinement_ends_a_run_it_cannot_step() -> None:
    solver, scripted, fields = refined(refusals=5, stop_after=2)

    result = solver.step(fields)

    assert not result.accepted
    assert result.stop_reason == "solver_stopped:scripted"
    assert result.rejects == 2
    assert len(scripted.calls) == 2


def test_the_refinement_is_told_the_time_to_the_end_of_a_bounded_run() -> None:
    solver, scripted, fields = refined()
    now = float(fields.observables["time"])

    solver.step(fields, t_end=now + 0.25)

    assert scripted.calls == [pytest.approx(0.25)]
