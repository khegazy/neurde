# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The optional closures of the lattice step held as ``solver.subgrid``."""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for

WEAKLY = "testing/minimal_weakly"
GAS = "testing/minimal_compressible"
EDDY = "+subgrid/eddy@case.subgrid.eddy=wale"
SENSOR = "+subgrid/shock@case.subgrid.shock=pressure_sensor"


def closures_of(case: str, *overrides: str) -> tuple[LBMSolver, Fields]:
    solver = fresh_solver_for(case, *overrides)
    solver = lbm_solver(solver)
    return solver, initial_fields(compose_case(case, list(overrides)), solver)


def test_a_case_with_no_closure_leaves_the_time_the_physics_states() -> None:
    solver, fields = closures_of(WEAKLY)
    time = torch.full(fields.observables["density"].shape, 0.8, dtype=torch.float64)

    assert solver.subgrid.present == {}
    assert (
        solver.subgrid.time_scale(
            fields, label="F", time_scale=time, is_mass=True, shares_viscous_time=True
        )
        is time
    )


def test_the_closures_a_case_states_are_named_for_what_they_are() -> None:
    eddy_solver, _ = closures_of(WEAKLY, EDDY)
    gas_solver, _ = closures_of(GAS, SENSOR)

    assert list(eddy_solver.subgrid.present) == ["eddy closure"]
    assert eddy_solver.subgrid.effective is None
    assert eddy_solver.statistics_owners()["eddy"] is eddy_solver.subgrid.eddy
    assert list(gas_solver.subgrid.present) == ["shock viscosity"]


def test_the_closures_are_parts_of_the_solver_module() -> None:
    """So that a device move, a train/eval switch and a parameter count reach them."""
    eddy_solver, _ = closures_of(WEAKLY, EDDY)
    gas_solver, _ = closures_of(GAS, SENSOR)
    eddy_modules = list(eddy_solver.modules())
    gas_modules = list(gas_solver.modules())

    assert eddy_solver.subgrid in eddy_modules
    assert eddy_solver.subgrid.eddy in eddy_modules
    assert gas_solver.subgrid in gas_modules
    assert gas_solver.subgrid.shock in gas_modules


def test_a_population_with_a_time_of_its_own_is_left_out_of_the_shock_viscosity() -> (
    None
):
    """The sensor reads the physics' viscous time, which such a population does not
    relax at."""
    solver, fields = closures_of(GAS, SENSOR)
    time = torch.full(fields.observables["density"].shape, 0.8, dtype=torch.float64)
    sensor = solver.subgrid.shock
    assert sensor is not None
    seen: list[str] = []
    sensor.register_forward_pre_hook(lambda *_: seen.append("sensor"))

    with torch.no_grad():
        solver.subgrid.time_scale(
            fields, label="F", time_scale=time, is_mass=True, shares_viscous_time=False
        )
        assert seen == []
        solver.subgrid.time_scale(
            fields, label="F", time_scale=time, is_mass=True, shares_viscous_time=True
        )
        assert seen == ["sensor"]
