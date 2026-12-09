# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/solver.py`: which clock a resumed rollout starts from.

A saved state can carry any of three clocks, and each is a step count only after the
right conversion: ``time_index`` already is one in every unit system; ``time`` is
PHYSICAL, so it is a step count once divided by the step; ``time_convection`` is
dimensionless, so it is one once multiplied by ``convection_time_ref``. The resolver
prefers them in that order and falls back to zero, and a state produced by a rollout must
resume to the step it was produced at from any one of its channels.
"""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from tests.support.fields import uniform_lbm_fields
from tests.support.solvers import fresh_solver_for, resume_index, rollout_clock

CONVECTION_TIME_REF = 100.0


@pytest.fixture
def solver():
    solver = fresh_solver_for("testing/minimal_weakly")
    kinetic_solver_of(solver).convection.convection_time_ref = torch.tensor(
        CONVECTION_TIME_REF, dtype=torch.float64
    )
    return solver


def _tensor(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


def test_the_step_index_wins_over_every_other_channel(solver) -> None:
    observables = {
        "time": _tensor(12.0),
        "time_convection": _tensor(0.5),
        "time_index": 99,
    }

    assert resume_index(solver, observables) == 99


def test_physical_time_is_divided_by_the_step(solver) -> None:
    observables = {"time": _tensor(6.0), "time_convection": _tensor(0.5)}

    assert resume_index(solver, observables, dt=0.5) == 12


def test_the_convective_time_is_the_fallback_then_zero(solver) -> None:
    assert resume_index(solver, {"time_convection": _tensor(0.5)}) == 50
    assert resume_index(solver, {"time_index": torch.tensor(99)}) == 99
    assert resume_index(solver, {}) == 0


@pytest.mark.parametrize("channel", ["time_index", "time", "time_convection"])
def test_a_produced_step_resumes_to_the_same_index_from_any_one_channel(
    solver, channel: str
) -> None:
    observables = rollout_clock(solver, accepted_steps=42).observables

    assert resume_index(solver, {channel: observables[channel]}) == 42


def test_base_solver_compute_observables_delegates_finalize_to_physics() -> None:
    case = "testing/minimal"
    solver = fresh_solver_for(case)
    fields = uniform_lbm_fields(solver, temperature=1.0)

    observables = kinetic_solver_of(solver).compute_observables(fields)

    assert "density" in observables
    shape = tuple(solver.context.geometry.local_shape)
    assert observables["density"].shape == (1, 1, *shape)
    assert torch.isfinite(observables["density"]).all()
