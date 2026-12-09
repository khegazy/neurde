# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The time scheme of a finite-volume solver: which one it holds and when the step calls it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.initialization.state import initial_state
from neurde.solver.finite_volume.timescheme import TrapezoidScheme
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    invoke_step,
    prepare_trial_dt,
)
from tests.support.solvers import build_finite_volume, solver_default_dtype

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

SMALL_SOD = "case.discretization.spatial.grid=[16]"
TRANSPORTS = {
    "dugks": [],
    "semi_lagrangian": ["solver=finite_volume_semi_lagrangian"],
}


class RecordingScheme:
    """A scheme that runs the trapezoid and records the phases that the step calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.trapezoid = TrapezoidScheme()

    def collide(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """Record the phase, then collide as the trapezoid does."""
        self.calls.append("collide")
        return self.trapezoid.collide(solver, fields)

    def advect(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """Record the phase, then advect as the trapezoid does."""
        self.calls.append("advect")
        return self.trapezoid.advect(solver, fields)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_finite_volume_solver_holds_the_trapezoid_scheme_by_default(
    transport: str,
) -> None:
    run_cfg = compose_case("sod/default", [SMALL_SOD, *TRANSPORTS[transport]])
    solver = finite_volume_solver(build_finite_volume(run_cfg))

    assert isinstance(solver.time_scheme, TrapezoidScheme)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_step_runs_the_collide_phase_of_its_scheme_and_then_the_advect_phase(
    transport: str,
) -> None:
    run_cfg = compose_case("sod/default", [SMALL_SOD, *TRANSPORTS[transport]])
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    scheme = RecordingScheme()
    solver.time_scheme = scheme

    solver.single_step_collide_advect(fields)

    assert scheme.calls == ["collide", "advect"]
    assert solver.work.require_scratch().has_advected


def density_after_a_varied_step(steps: int, variation: float) -> torch.Tensor:
    """
    The density of a smooth wave after the time ``16 * 0.6`` CFL steps, in *steps*
    steps.

    The steps are ``T / steps (1 + variation sin(2 pi (i + 1/2) / steps))`` scaled to sum
    to ``T``, so the run ends at the same time at every count. The gas is a wave of 20 per
    cent on 128 cells at a viscosity of 0.1, where the trapezoid has
    no other first-order term.
    """
    cells = 128
    run_cfg = compose_case(
        "testing/finite_volume_sl_periodic",
        [
            f"case.discretization.spatial.grid=[{cells}]",
            "~case.solver.transport",
            "++case.solver.transport={type: semi_lagrangian, reconstruction: parabolic3}",
            "case.solver.cfl=3.0",
            "case.physics.parameters.dynamic_viscosity=0.1",
        ],
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        phase = 2 * math.pi * (torch.arange(cells, dtype=x.dtype) + 0.5) / cells
        return {
            "density": 1 + 0.2 * torch.sin(phase),
            "velocity": 0.2 * torch.sin(phase + 1.0) * torch.ones_like(x),
            "pressure": 1 + 0.1 * torch.cos(phase),
        }

    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(solver, run_cfg, observables), settle=False
        )
        prepare_trial_dt(solver, fields)
        total = 16 * 0.6 * float(solver.step_policy.trial_dt)
        weights = [
            1 + variation * math.sin(2 * math.pi * (i + 0.5) / steps)
            for i in range(steps)
        ]
        for weight in weights:
            fields, accepted = invoke_step(
                solver, fields, max_dt=weight * total / sum(weights)
            )
            assert accepted
        return fields.observables["density"].clone()


def test_a_step_that_varies_smoothly_leaves_the_trapezoid_second_order() -> None:
    """The stored populations hold the offset of the step that made them, so a collide
    at another step reads the wrong size of it, by ``(dt - h) / 2`` times the rate of
    the collision. Without the move to the step of the trial, a step that varies by 30
    per cent over the run turns the second order of the scheme into the first (1.35
    between 64 and 128 steps, against 2.10 with it). The order is that of the Cauchy
    differences of the density at 32, 64 and 128 steps, which have the error of the read
    in common."""
    final = [density_after_a_varied_step(steps, 0.3) for steps in (32, 64, 128)]

    coarse = float((final[0] - final[1]).abs().mean())
    fine = float((final[1] - final[2]).abs().mean())

    assert math.log2(coarse / fine) > 1.8
