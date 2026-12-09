# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What an immersed body states in the case's units reaches the solver in lattice units.

The `ibm` block of an obstacle holds a wall temperature, a temperature gradient
(`wall_temperature_gradient`) and a spin (`angular_velocity`). A case writes them in its own units, as it
writes the wall temperature of a link wall. The manager converts them when it sets the
obstacle up. A scaled SI system has a factor for each that is neither 1 nor shared, so a
number read in the wrong units shows. Both solver families build the same manager.
"""

from __future__ import annotations

import pytest
from neurde.solver.base.solver import BaseSolver
from tests.support.assertions import RTOL, present
from tests.support.cases import SI_SCALED_CELL, SI_SCALED_STEP
from tests.support.ibm import ibm_manager
from tests.support.solvers import fresh_solver_for

LBM_BOX = "testing/minimal_compressible"
FINITE_VOLUME_BOX = "testing/finite_volume_2d_uniform"

WALL_TEMPERATURE = 150.0
GRADIENT = 3.0
SPIN = 10.0

BOXES = {
    "lbm": (LBM_BOX, ()),
    "finite_volume": (
        FINITE_VOLUME_BOX,
        ("++case.discretization.spatial.length=[0.16,0.16]",),
    ),
}
# A box of each solver family. The finite-volume one states its length, which the scaled cell and
# its 16 cells fix.

LATTICE_CELL = {"lbm": 1.0, "finite_volume": 1 / 16}
"""A cell of each box in its own units, so that the radius is three cells everywhere."""


def _body(radius: float, spin: str) -> str:
    return (
        "{kind: Cylinder, enforcement: continuum_ibm, control_id: body, "
        f"center: {{cell: [8, 8]}}, radius: {radius}, "
        "ibm: {delta: peskin_4, interior: fluid, thermal: hybrid_dirichlet, "
        f"wall_temperature: {WALL_TEMPERATURE}, wall_temperature_gradient: {GRADIENT}, "
        f"angular_velocity: {spin}}}}}"
    )


def solver_with_body(
    box: str, *, variant: str | None, spin: str = str(SPIN)
) -> BaseSolver:
    case, extra = BOXES[box]
    cell = SI_SCALED_CELL if variant == "SI_scaled" else LATTICE_CELL[box]
    return fresh_solver_for(
        case, f"+case.obstacles=[{_body(3 * cell, spin)}]", *extra, variant=variant
    )


@pytest.mark.parametrize("box", BOXES)
def test_a_body_in_a_scaled_system_has_its_temperature_gradient_and_spin_in_lattice_units(
    box: str,
) -> None:
    solver = solver_with_body(box, variant="SI_scaled")
    (body,) = ibm_manager(solver).obstacles
    units = solver.context.units
    temperature_factor = present(units["temperature"].factor)

    assert temperature_factor != 1.0
    assert present(body.prescribed_temperature) == pytest.approx(
        WALL_TEMPERATURE / temperature_factor, rel=RTOL
    )
    assert body.prescribed_wall_temperature_gradient == pytest.approx(
        GRADIENT * SI_SCALED_CELL / temperature_factor, rel=RTOL
    )
    assert body.angular_velocity == pytest.approx(SPIN * SI_SCALED_STEP, rel=RTOL)


@pytest.mark.parametrize("box", BOXES)
def test_the_temperature_of_a_body_converts_as_the_wall_temperature_of_a_link_wall(
    box: str,
) -> None:
    solver = solver_with_body(box, variant="SI_scaled")
    (body,) = ibm_manager(solver).obstacles
    assert isinstance(solver, BaseSolver)

    assert present(body.prescribed_temperature) == pytest.approx(
        solver.scalar_to("temperature", WALL_TEMPERATURE).item(), rel=RTOL
    )


@pytest.mark.parametrize("box", BOXES)
def test_a_spin_vector_converts_each_component(box: str) -> None:
    solver = solver_with_body(box, variant="SI_scaled", spin=f"[0.0, 0.0, {SPIN}]")
    (body,) = ibm_manager(solver).obstacles

    assert body.angular_velocity == pytest.approx(
        [0.0, 0.0, SPIN * SI_SCALED_STEP], rel=RTOL
    )


@pytest.mark.parametrize("box", BOXES)
def test_a_body_in_lattice_units_keeps_the_numbers_it_states(box: str) -> None:
    solver = solver_with_body(box, variant="lattice")
    (body,) = ibm_manager(solver).obstacles

    assert body.prescribed_temperature == WALL_TEMPERATURE
    assert body.prescribed_wall_temperature_gradient == GRADIENT
    assert body.angular_velocity == SPIN
