# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Case plugins the runtime resolves (`neurde/initialization/hooks.py`)."""

from __future__ import annotations

import pytest
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.obstacles.geometry import Cylinder
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.contexts import complete_physics_parameters
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume


def test_the_cylinder_module_hook_closes_the_freestream_velocity_and_viscosity() -> (
    None
):
    closed = complete_physics_parameters(
        compose_case("flow_around_objects/cylinder"), kind=CompressibleFluidsParameters
    )
    assert present(closed.reference).velocity is not None
    assert closed.dynamic_viscosity is not None


def test_the_cylinder_freestream_viscosity_uses_the_physical_diameter() -> None:
    """The Reynolds hold uses D = 2 R dx, not the cell-count diameter."""
    run_cfg = compose_case("ibm/cylinder_finite_volume")
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    closed = solver.physics.physics_parameters
    u_inf = float(present(closed.reference).velocity.reshape(-1)[0])
    re = float(closed.reynolds.reshape(-1)[0])
    dx = float(solver.context.grid.dx)
    obstacles = solver.obstacles.case.continuum_ibm or []
    obstacle = next(b for b in obstacles if str(b.control_id) == "body")
    radius_cells = float(narrow(obstacle.geometry, Cylinder).radius)
    L_phys = 2.0 * radius_cells * dx
    nu = float(closed.dynamic_viscosity.reshape(-1)[0])
    assert float(present(closed.reference).length.reshape(-1)[0]) == pytest.approx(
        L_phys
    )
    assert nu == pytest.approx(u_inf * L_phys / re, rel=1e-12)
