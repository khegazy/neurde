# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``flow_around_objects/naca0012_laminar``: the chord Reynolds number, the start, and how
the flow depends on the thickness of the section.

A design loop changes the thickness by less than a cell. With exact link fractions the
flow changes in proportion to the change, and with halfway links it does not change
until a cell flips.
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
    rollout_from_case_initialize,
    solver_default_dtype,
)

CASE = "flow_around_objects/naca0012_laminar"
MACH, REYNOLDS = 0.1, 100.0
SPEED = MACH / math.sqrt(3.0)
SMALL = [
    "case.discretization.spatial.grid=[96,48]",
    "++case.obstacles.0.chord=24",
    "++case.obstacles.0.leading_edge=[24.5,24.0]",
    "++case.physics.parameters.reference.length=24.0",
]
PLAIN_BGK = ["~case.collision.stabilizer", "++case.collision.type=BGK"]
BASE_THICKNESS = 0.14


def x_momentum(delta: float, *wall: str, steps: int = 240) -> tuple[float, int]:
    """The total x momentum after *steps* steps of the section ``BASE + delta``
    thick."""
    run_cfg = compose_case(
        CASE,
        [
            *SMALL,
            *PLAIN_BGK,
            f"++case.obstacles.0.thickness={BASE_THICKNESS + delta}",
            *wall,
        ],
    )
    solver, discretization = build_solver(run_cfg)
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )
    density = observables["density"][0, 0, -1]
    velocity = observables["velocity"][0, 0, -1]
    solid = kinetic_solver_of(solver).obstacles.case.link_wall_mask
    return float((density * velocity).sum()), int(present(solid).sum())


def test_the_reynolds_number_of_the_case_is_the_chord_s() -> None:
    """``U c / nu`` is 100 with ``c`` the reference length, and the chord is that
    length."""
    run_cfg = compose_case(CASE, SMALL)
    solver, _ = build_solver(run_cfg)
    kinetic = kinetic_solver_of(solver)
    nu = float(present(kinetic.physics.kinematic_viscosity_lattice))
    airfoil = narrow(kinetic.obstacles.case.link_walls[0], Airfoil)

    assert SPEED * airfoil.chord / nu == pytest.approx(REYNOLDS, rel=1e-9)


def test_the_initial_state_is_the_freestream_with_the_airfoil_at_rest() -> None:
    run_cfg = compose_case(CASE, SMALL)
    solver, discretization = build_solver(run_cfg)
    kinetic = kinetic_solver_of(solver)
    solid = present(kinetic.obstacles.case.link_wall_mask)

    with solver_default_dtype(solver):
        fields = run_initialize(kinetic, run_cfg, discretization).fields
    velocity = fields.observables["velocity"][0]

    assert int(solid.sum()) > 0
    assert bool((velocity[:, solid] == 0.0).all())
    torch.testing.assert_close(
        velocity[0][~solid],
        torch.full_like(velocity[0][~solid], SPEED),
        rtol=1e-12,
        atol=0.0,
    )
    assert bool((velocity[1] == 0.0).all())
    assert float(fields.observables["density"].min()) == 1.0


def test_with_halfway_links_the_flow_does_not_change_until_a_cell_flips() -> None:
    base, cells = x_momentum(0.0)

    changed = [x_momentum(delta) for delta in (1e-7, 1e-5, 1e-4)]

    assert [n for _, n in changed] == [cells] * 3
    assert [value for value, _ in changed] == [base] * 3


def test_with_exact_link_fractions_the_flow_changes_in_proportion_to_the_thickness() -> (
    None
):
    """
    The change of the momentum over the change of the thickness is the same from 1e-7 to
    1e-5.

    A step of 1e-7 of the thickness moves the wall by 2e-6 of a cell, so the differences
    are far below any threshold of the solver and the ratio is the derivative.
    """
    bouzidi = "++case.obstacles.0.wall.geometry=bouzidi"
    base, cells = x_momentum(0.0, bouzidi)

    ratios = []
    for delta in (1e-7, 1e-6, 1e-5):
        value, count = x_momentum(delta, bouzidi)
        assert count == cells
        ratios.append((value - base) / delta)

    assert abs(ratios[0]) > 1.0
    for ratio in ratios[1:]:
        assert ratio == pytest.approx(ratios[0], rel=1e-3)
