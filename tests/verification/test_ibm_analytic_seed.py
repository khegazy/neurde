# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The analytic seed of the continuum-IBM verification cases
(`simulations/ibm/verify.py`, `task.protocol=hold_analytic`): it paints a gap's observables
on an initial condition that has no populations yet, and leaves populations that are
those observables' equilibria."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.solver.base import KineticSolver
from simulations.ibm.verify import prepare_hold_analytic
from tests.support.cases import compose_case
from tests.support.solvers import (
    fresh_solver_for,
    kinetic_solver_of,
    solver_default_dtype,
)


def _seeded(case: str) -> tuple[KineticSolver, Fields]:
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)
    solver = kinetic_solver_of(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = run_initialize(
            solver, run_cfg, run_cfg.simulation.discretization
        ).fields
        assert len(fields.dists) == 0
        prepare_hold_analytic(solver, fields)
    return solver, fields


@pytest.mark.parametrize("case", ["ibm/thermal_couette", "ibm/thermal_conduction"])
def test_the_analytic_seed_leaves_the_equilibrium_of_the_painted_observables(
    case: str,
) -> None:
    solver, fields = _seeded(case)

    for label in solver.dist_labels:
        population = fields.dists[label]
        assert torch.isfinite(population).all()
        torch.testing.assert_close(population, fields.dists[f"{label}eq"])


def test_the_conduction_seed_is_a_fluid_at_rest_with_a_linear_temperature() -> None:
    _, fields = _seeded("ibm/thermal_conduction")

    temperature = fields.observables["temperature"][0, 0, 0]
    speed = fields.observables["velocity"].abs().amax()
    middle = temperature.shape[0] // 2

    assert float(speed) == 0.0
    walls = (float(temperature[0]), float(temperature[-1]))
    assert float(temperature[middle]) == pytest.approx(sum(walls) / 2, rel=0.05)
