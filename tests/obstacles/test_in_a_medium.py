# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles a porous medium takes, whichever solver steps them
(`neurde.obstacles.loader.refuse_in_a_medium`): a wall at rest, link or immersed, and no
other.

A moving wall and a held state are authored in one of the two conventions of a medium
(the superficial velocity and the pore one), and neither solver has a validated form of
them.
"""

from __future__ import annotations

import pytest
from tests.support.cases import compose_case
from tests.support.solvers import build_solver

LBM = "doubly_periodic/shear_layer"
FINITE_VOLUME = "testing/finite_volume_weakly_compressible_2d"
MEDIUM = "++case.porous_medium={value: 0.5}"
WALL = (
    "{kind: Cylinder, enforcement: link_wall, control_id: body, center: [16.0, 16.0], "
    "radius: 4.0, wall: {type: solid_wall}}"
)
IMMERSED = (
    "{kind: Cylinder, enforcement: continuum_ibm, control_id: body, "
    "center: [16.0, 16.0], radius: 4.0, ibm: {delta: peskin_4, interior: fluid}}"
)
FAMILIES = pytest.mark.parametrize(
    "case", [LBM, FINITE_VOLUME], ids=("lbm", "finite_volume")
)


def grid(case: str) -> tuple[str, ...]:
    return ("case.discretization.spatial.grid=[32,32]",) if case == LBM else ()


@FAMILIES
@pytest.mark.parametrize("obstacle", [WALL, IMMERSED], ids=("link wall", "immersed"))
def test_an_obstacle_at_rest_is_built_in_a_medium(case: str, obstacle: str) -> None:
    run_cfg = compose_case(
        case, [*grid(case), MEDIUM, f"++case.obstacles=[{obstacle}]"]
    )

    solver, _ = build_solver(run_cfg)

    assert solver is not None


@FAMILIES
@pytest.mark.parametrize(
    ("obstacle", "bindings", "reason"),
    [
        (
            WALL,
            [
                "++case.runtime_control.tracks.x={type: linear, time: accepted_step, "
                "t0: 0, t1: 4, y0: 16.0, y1: 17.0}",
                "++case.runtime_control.bindings=[{track: x, "
                "target: obstacles.body.pose.center.x}]",
            ],
            "obstacles.body.pose.center.x",
        ),
        (
            IMMERSED,
            [
                "++case.runtime_control.tracks.r={type: linear, time: accepted_step, "
                "t0: 0, t1: 4, y0: 4.0, y1: 5.0}",
                "++case.runtime_control.bindings=[{track: r, "
                "target: geometry.body.params.radius}]",
            ],
            "geometry.body.params.radius",
        ),
        (
            IMMERSED.replace("interior: fluid", "interior: blanked"),
            [],
            "blanks its interior",
        ),
        (
            IMMERSED.replace(
                "interior: fluid", "interior: fluid, angular_velocity: 0.01"
            ),
            [],
            "spins",
        ),
        (
            WALL.replace(
                "type: solid_wall",
                "type: fixed_equilibrium, density: 1.0, velocity: 0.0",
            ),
            [],
            "fixed equilibrium",
        ),
    ],
    ids=("moved pose", "moved radius", "blanked", "spinning", "held state"),
)
def test_an_obstacle_that_moves_or_holds_a_state_is_refused_in_a_medium(
    case: str, obstacle: str, bindings: list[str], reason: str
) -> None:
    run_cfg = compose_case(
        case, [*grid(case), MEDIUM, f"++case.obstacles=[{obstacle}]", *bindings]
    )

    with pytest.raises(ValueError, match=reason):
        build_solver(run_cfg)


def test_the_same_obstacles_are_built_in_a_clear_fluid() -> None:
    """The refusal is the medium's: a moving obstacle is a case in a clear fluid."""
    run_cfg = compose_case(
        FINITE_VOLUME,
        [
            f"++case.obstacles=[{WALL}]",
            "++case.runtime_control.tracks.x={type: linear, time: accepted_step, "
            "t0: 0, t1: 4, y0: 16.0, y1: 17.0}",
            "++case.runtime_control.bindings=[{track: x, "
            "target: obstacles.body.pose.center.x}]",
        ],
    )

    solver, _ = build_solver(run_cfg)

    assert solver is not None
