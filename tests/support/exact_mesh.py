# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A finite-volume case stepped a few accepted trials from its own initializer and scored against
the exact solution of the problem it states
(:func:`neurde.reference.group.exact_mesh_fields`)."""

from __future__ import annotations

import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.initialization.loader import case_initial_conditions
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.reference.group import MeshReference, exact_mesh_fields
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.solvers import fresh_solver_for


def exact_at(
    case: str, overrides: tuple[str, ...], steps: int
) -> tuple[float, MeshReference, dict[str, torch.Tensor]]:
    """``(t, exact, observables)`` of *case* after *steps* accepted trials: the elapsed
    time, the exact solution at it and the observables the solver holds."""
    run_cfg = compose_case(case, list(overrides))
    solver = fresh_solver_for(case, *overrides)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    elapsed = 0.0
    for _ in range(steps):
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        elapsed += solver.step_policy.trial_dt
    grid = solver.context.grid
    physics = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="a test"
    )
    exact = exact_mesh_fields(
        case_initial_conditions(
            run_cfg, resolve_discretization(run_cfg.simulation.discretization)
        ),
        gamma=float(physics.specific_heat_ratio),
        gas_constant=float(physics.R_specific),
        coordinates=[
            grid.cell_centers(axis, device=torch.device("cpu"), dtype=torch.float64)
            for axis in range(grid.D)
        ],
        lo=[0.0] * grid.D,
        length=list(grid.lengths),
        t=elapsed,
    )
    assert exact is not None
    observables = {
        name: value.detach().cpu().double()
        for name, value in fields.observables.items()
        if isinstance(value, torch.Tensor)
    }
    observables["pressure"] = (
        observables["density"] * float(physics.R_specific) * observables["temperature"]
    )
    return elapsed, exact, observables


def density_error(exact: MeshReference, observables: dict[str, torch.Tensor]) -> float:
    """The mean absolute error of the density over the scored cells, relative to the
    mean exact density there."""
    ours = observables["density"][0, 0]
    wanted = exact.fields["density"]
    return float(
        (ours - wanted).abs()[exact.scored].mean() / wanted[exact.scored].mean()
    )
