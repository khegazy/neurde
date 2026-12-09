# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The thermal values of a link wall are stated in the case's units.

A wall's `wall_flux` is a flux of temperature, `-D dT/dn = F`, so a temperature times a
speed. Its `reaction_rate` is the `k_r` of `F = k_r (T_eq - T)`, so a speed. The manager
converts both when it builds the wall, as it converts `equilibrium_temperature`. The
scaled SI system has a temperature factor and a speed factor that differ from each other
and from 1.
"""

from __future__ import annotations

import pytest
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    AdiabaticWall,
    RobinWall,
)
from tests.support.assertions import RTOL, narrow, present
from tests.support.cases import SI_SCALED_CELL, SI_SCALED_STEP
from tests.support.lbm import OPEN_X_CASE, lbm_solver
from tests.support.solvers import fresh_solver_for

GRID = 16
WALL_FLUX = 3.0
REACTION_RATE = 0.2
EQUILIBRIUM_TEMPERATURE = 150.0


def _wall(low: list[int], high: list[int], thermal: str, cell: float) -> str:
    corners = f"low: {[i * cell for i in low]}, high: {[i * cell for i in high]}"
    return (
        f"{{kind: Box, enforcement: link_wall, {corners}, "
        "wall: {type: solid_wall, momentum: stationary_noslip, geometry: halfway, "
        f"interior: fixed_equilibrium, reconstruction: halfway, {thermal}}}}}"
    )


def _thermal_walls(variant: str, cell: float):
    """The thermal conditions of an adiabatic wall with a flux and a Robin wall."""
    walls = ", ".join(
        [
            _wall(
                [0, 0],
                [0, GRID - 1],
                f"thermal: adiabatic, wall_flux: {WALL_FLUX}",
                cell,
            ),
            _wall(
                [1, GRID - 1],
                [GRID - 2, GRID - 1],
                f"thermal: robin, reaction_rate: {REACTION_RATE}, "
                f"equilibrium_temperature: {EQUILIBRIUM_TEMPERATURE}",
                cell,
            ),
        ]
    )
    solver = fresh_solver_for(
        OPEN_X_CASE,
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        "~case.boundary_conditions",
        "+case.boundary_conditions={}",
        f"+case.obstacles=[{walls}]",
        variant=variant,
    )
    bound = lbm_solver(solver).obstacles.walls
    assert bound is not None
    adiabatic, robin = (obstacle.thermal for obstacle in bound.bound_obstacles)
    return solver, narrow(adiabatic, AdiabaticWall), narrow(robin, RobinWall)


def test_a_wall_in_a_scaled_system_has_its_flux_and_rate_in_lattice_units() -> None:
    solver, adiabatic, robin = _thermal_walls("SI_scaled", SI_SCALED_CELL)
    temperature_factor = present(solver.context.units["temperature"].factor)
    speed = SI_SCALED_CELL / SI_SCALED_STEP

    assert temperature_factor != 1.0
    assert adiabatic.wall_flux == pytest.approx(
        WALL_FLUX / (temperature_factor * speed), rel=RTOL
    )
    assert robin.reaction_rate == pytest.approx(REACTION_RATE / speed, rel=RTOL)


def test_the_equilibrium_temperature_of_a_robin_wall_still_converts_with_them() -> None:
    solver, _, robin = _thermal_walls("SI_scaled", SI_SCALED_CELL)

    assert robin.equilibrium_temperature == pytest.approx(
        EQUILIBRIUM_TEMPERATURE / present(solver.context.units["temperature"].factor),
        rel=RTOL,
    )


def test_a_wall_in_lattice_units_keeps_the_numbers_it_states() -> None:
    _, adiabatic, robin = _thermal_walls("lattice", 1.0)

    assert adiabatic.wall_flux == WALL_FLUX
    assert robin.reaction_rate == REACTION_RATE
