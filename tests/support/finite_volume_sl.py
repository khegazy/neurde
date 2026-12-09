# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Semi-Lagrangian finite-volume runs painted by hand: a box of a case with the primitives a test
chooses, stepped through the solver's own trial.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from neurde.fields import Fields
from tests.support.cases import compose_case
from tests.support.fields import field_axes_from_mesh_primitives, initial_fields
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.solvers import build_finite_volume

PERIODIC_CASE = "testing/finite_volume_sl_periodic"

Primitive = Callable[[torch.Tensor], torch.Tensor]


def box(*overrides: str):
    """The periodic semi-Lagrangian case with *overrides*: ``(run_cfg, solver)``, its domain
    boundary staged."""
    run_cfg = compose_case(PERIODIC_CASE, list(overrides))
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    initial_fields(run_cfg, solver)
    return run_cfg, solver


def reflective_walls(cells: int, length: float) -> list[str]:
    """Overrides that close the case's box of *cells* cells and *length* with a slip
    wall at both ends."""
    return [
        "boundary_conditions=open_ends",
        "++case.boundary_conditions.x.low.type=reflective",
        "++case.boundary_conditions.x.high.type=reflective",
        f"++case.discretization.spatial.grid=[{cells}]",
        f"++case.discretization.spatial.length=[{length}]",
    ]


def painted(
    solver,
    density: Primitive,
    *,
    velocity: Primitive | None = None,
    pressure: Primitive | None = None,
) -> Fields:
    """Equilibrium populations of the primitives, ``density(x)``, ``velocity(x)`` and
    ``pressure(x)`` (rest and ``p = 1`` when omitted) at the cell centres of the box."""
    grid = solver.context.grid
    numeric = solver.numeric
    x = grid.cell_centers(0, device=numeric.device, dtype=numeric.dtype)
    rho = density(x)
    observables = field_axes_from_mesh_primitives(
        rho,
        torch.zeros_like(x) if velocity is None else velocity(x),
        torch.ones_like(x) if pressure is None else pressure(x),
        mass=solver.kinetics.populations.mass_observable,
        spatial_ndim=1,
        velocity_components=int(solver.lattice.D),
        R_specific=float(solver.physics.physics_parameters.R_specific),
    )
    return solver.seed_populations_from_observables(
        solver.initialize_from_primitives(observables), settle=False
    )


def stepped(solver, fields: Fields, steps: int) -> Fields:
    """*fields* after *steps* accepted trials."""
    for _ in range(steps):
        fields, accepted = invoke_step(solver, fields)
        assert accepted
    return fields
