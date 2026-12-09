# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The wall temperature of a finite-volume link wall is stated in the case's units."""

from __future__ import annotations

import pytest
from neurde.solver.base import BaseSolver
from tests.support.assertions import RTOL, present
from tests.support.cases import SI_SCALED_CELL
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for

WALL_TEMPERATURE = 150.0

BOX = "testing/finite_volume_2d_uniform"
BOX_CELLS = 16


def _isothermal_cylinder(variant: str, cell: float) -> BaseSolver:
    """The 16-cell box of the fixture with a Grad isothermal cylinder in its middle."""
    body = (
        "{kind: Cylinder, enforcement: link_wall, control_id: body, "
        f"center: {{cell: [8, 8]}}, radius: {3 * cell}, wall: {{type: solid_wall, "
        "reconstruction: grad, thermal: isothermal, "
        f"wall_temperature: {WALL_TEMPERATURE}}}}}"
    )
    return fresh_solver_for(
        BOX,
        f"+case.obstacles=[{body}]",
        f"++case.discretization.spatial.length={[BOX_CELLS * cell] * 2}".replace(
            " ", ""
        ),
        variant=variant,
    )


def test_a_wall_in_a_scaled_system_has_its_temperature_in_lattice_units() -> None:
    solver = _isothermal_cylinder("SI_scaled", SI_SCALED_CELL)
    walls = present(finite_volume_solver(solver).obstacles.walls)
    temperature_factor = present(solver.context.units["temperature"].factor)

    assert temperature_factor != 1.0
    assert present(walls.bound_obstacles[0].spec.wall_temperature) == pytest.approx(
        WALL_TEMPERATURE / temperature_factor, rel=RTOL
    )


def test_a_wall_in_lattice_units_keeps_the_temperature_it_states() -> None:
    walls = present(
        finite_volume_solver(
            _isothermal_cylinder("lattice", 1 / BOX_CELLS)
        ).obstacles.walls
    )

    assert walls.bound_obstacles[0].spec.wall_temperature == WALL_TEMPERATURE
