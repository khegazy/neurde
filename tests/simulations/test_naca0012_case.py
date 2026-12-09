# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``flow_around_objects/naca0012``: the Reynolds number is the chord's, and the airfoil is
solid.

The case is the cylinder case with an ``Airfoil`` obstacle. Its initializer is the shared
freestream initializer of the group.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.obstacles.geometry import Airfoil
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.solvers import (
    build_solver,
    solver_default_dtype,
    steps_from_case_initialize,
)

MACH, GAMMA, TEMPERATURE, REYNOLDS = 1.5, 1.4, 0.2, 10000.0
SPEED = MACH * math.sqrt(GAMMA * TEMPERATURE)


def small_case(chord: int, cells: int = 96) -> list[str]:
    return [
        f"case.discretization.spatial.grid=[{cells},{cells // 2}]",
        f"++case.obstacles.0.chord={chord}",
        f"++case.obstacles.0.leading_edge=[{cells // 4 + 0.5},{cells // 4}.0]",
    ]


@pytest.mark.parametrize("chord", [16, 24, 40])
def test_the_reynolds_number_of_the_case_is_the_chord_s(chord: int) -> None:
    """``U c / nu`` is 1e4 at every chord: the length of the Reynolds number is the
    chord."""
    run_cfg = compose_case("flow_around_objects/naca0012", small_case(chord, 4 * chord))
    solver, _ = build_solver(run_cfg)
    nu = float(present(kinetic_solver_of(solver).physics.kinematic_viscosity_lattice))

    assert SPEED * chord / nu == pytest.approx(REYNOLDS, rel=1e-9)


def test_the_initial_state_is_the_freestream_with_the_airfoil_at_rest() -> None:
    run_cfg = compose_case("flow_around_objects/naca0012", small_case(32))
    solver, discretization = build_solver(run_cfg)
    kinetic = kinetic_solver_of(solver)
    airfoil = narrow(kinetic.obstacles.case.link_walls[0], Airfoil)

    with solver_default_dtype(solver):
        fields = run_initialize(kinetic, run_cfg, discretization).fields
    velocity = fields.observables["velocity"][0]
    speed_x, speed_y = velocity[0], velocity[1]
    solid = airfoil.mask

    # The 0012 area is 0.08221 c^2. The count differs by 3 standard deviations of the
    # staircase, 3 sqrt(perimeter / 12) = 7 cells, and by the cells of thin columns, at most 3.
    assert abs(int(solid.sum()) - 0.08221 * 32**2) < 10
    assert airfoil.chord == 32.0
    assert bool((speed_x[solid] == 0.0).all())
    assert bool((speed_y[solid] == 0.0).all())
    torch.testing.assert_close(
        speed_x[~solid], torch.full_like(speed_x[~solid], SPEED), rtol=1e-12, atol=0.0
    )
    assert bool((speed_y[~solid] == 0.0).all())
    assert kinetic.obstacles.case.link_wall_mask is not None


def test_the_leading_edge_of_the_case_is_where_the_comment_says() -> None:
    """
    The leading edge is 100 cells from the inflow face, at the middle of the 600 cells.

    On the cell index grid, where cell ``j`` is at ``j``, the middle of 600 cells is 299.5.
    The mask is then symmetric about that row, which no other leading edge gives.
    """
    solver, _ = build_solver(compose_case("flow_around_objects/naca0012"))
    airfoil = narrow(kinetic_solver_of(solver).obstacles.case.link_walls[0], Airfoil)

    assert airfoil.leading_edge == pytest.approx((100.0, 299.5))
    assert airfoil.chord == 150.0
    assert torch.equal(airfoil.mask, airfoil.mask.flip(1))
    columns = torch.nonzero(airfoil.mask)[:, 0]
    # The nose is a point at x = 100, so the first cell centre inside is x = 101, where the
    # half thickness 5 t c a0 sqrt(1 / c) = 2.2 cells covers the two cells at y = 299, 300.
    assert int(columns.min()) == 101
    assert int(columns.max()) <= 250


def test_the_case_steps_with_the_exact_link_fractions_of_the_section() -> None:
    """``geometry: bouzidi`` cuts each link at the wall of the polygon, on both sides of
    1/2."""
    run_cfg = compose_case(
        "flow_around_objects/naca0012",
        [*small_case(40, 160), "++case.obstacles.0.wall.geometry=bouzidi"],
    )
    solver, discretization = build_solver(run_cfg)
    (bound,) = narrow_walls(solver)
    q = present(bound.links).require_link_fraction()

    steps = steps_from_case_initialize(solver, run_cfg, discretization, steps=3)

    assert steps >= 3
    assert float(q.min()) > 0.0
    assert float(q.max()) <= 1.0
    assert bool((q < 0.5).any()) and bool((q > 0.5).any())
    assert int((q == 0.5).sum()) < 0.2 * q.numel()


def narrow_walls(solver):
    walls = present(kinetic_solver_of(solver).obstacles.walls)
    return walls.bound_obstacles
