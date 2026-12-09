# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The thermal Couette top plate moves at the speed the case's parameter hook sets.

`parameters_calculator_thermal_couette` sets the top plate's velocity to the closed
freestream speed (``U = Ma c_s``) on the case's obstacles. Those obstacles are the ones the
solver steps, so the plate the solver sees moves at that speed and the bottom
plate stays at rest.
"""

from __future__ import annotations

import pytest
import torch
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from simulations.ibm.initialize import _couette_plate_geometry, couette_gap
from tests.support.assertions import RTOL, narrow, present
from tests.support.cases import (
    SI_SCALED_CELL,
    SI_SCALED_STEP,
    UNIT_VARIANTS,
    compose_case,
)
from tests.support.solvers import build_solver, rollout_from_case_initialize


def test_the_ibm_couette_top_plate_moves_at_the_closed_speed() -> None:
    solver, _ = build_solver(compose_case("ibm/thermal_couette"))
    solver = kinetic_solver_of(solver)
    speed = float(
        present(present(solver.physics).physics_parameters.reference).velocity
    )
    top = _couette_plate_geometry(solver, control_id="top")
    bottom = _couette_plate_geometry(solver, control_id="bottom")
    assert speed > 0
    torch.testing.assert_close(
        present(narrow(top, ContinuumIBMObstacle).wall_velocity)
        .reshape(-1)[0]
        .double(),
        torch.tensor(speed, dtype=torch.float64),
    )
    assert (
        float(present(narrow(bottom, ContinuumIBMObstacle).wall_velocity).abs().max())
        == 0.0
    )


def test_the_link_wall_couette_twin_gives_its_walls_the_same_speeds() -> None:
    """The initialize hook hands the plates' speeds to the walls the solver built, so
    the halfway-bounce-back twin drives the same gap the markers do."""
    run_cfg = compose_case("ibm/thermal_couette_link_wall", [HALFWAY_TOP])
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    speed = float(
        present(present(solver.physics).physics_parameters.reference).velocity
    )
    walls = kinetic_solver_of(solver).obstacles.walls
    assert walls is not None

    rollout_from_case_initialize(solver, run_cfg, discretization, steps=1)

    by_id = {
        str(bound.geometry.control_id): bound.wall_velocity
        for bound in walls.bound_obstacles
    }
    assert by_id["top"] is not None and by_id["bottom"] is not None
    assert float(by_id["top"].reshape(-1)[0]) == pytest.approx(speed)
    assert float(by_id["bottom"].abs().max()) == 0.0


# A halfway isothermal wall is bounce-back and holds no wall temperature.
HALFWAY_TOP = "case.obstacles.1.wall.wall_temperature=null"


def _scaled_plates() -> list[str]:
    """The plates of the Couette cases (48 by 202 cells) in the scaled SI system."""
    plates = {0: ([0, 50], [47, 50]), 1: ([0, 151], [47, 151])}
    return [
        *UNIT_VARIANTS["SI_scaled"],
        *(
            f"case.obstacles.{index}.{key}={[c * SI_SCALED_CELL for c in corner]}"
            for index, corners in plates.items()
            for key, corner in zip(("low", "high"), corners, strict=True)
        ),
    ]


def _case_speed(solver: BaseSolver) -> float:
    """``U = Ma c_s`` in the case's units (m/s), which the parameters hook computes."""
    parameters = present(present(kinetic_solver_of(solver).physics).physics_parameters)
    return float(present(parameters.reference).velocity)


def test_the_ibm_couette_plate_is_stated_in_metres_per_second_in_an_si_case() -> None:
    """The hook computes ``U`` in the case's units, and the plate holds cells per
    step."""
    solver, _ = build_solver(compose_case("ibm/thermal_couette", _scaled_plates()))
    top = _couette_plate_geometry(kinetic_solver_of(solver), control_id="top")
    bottom = _couette_plate_geometry(kinetic_solver_of(solver), control_id="bottom")
    speed = _case_speed(solver)

    assert speed > 0
    assert SI_SCALED_CELL / SI_SCALED_STEP != 1.0
    velocity = present(narrow(top, ContinuumIBMObstacle).wall_velocity)
    assert velocity.reshape(-1)[0].item() == pytest.approx(
        speed * SI_SCALED_STEP / SI_SCALED_CELL, rel=RTOL
    )
    assert (
        float(present(narrow(bottom, ContinuumIBMObstacle).wall_velocity).abs().max())
        == 0.0
    )


def test_the_link_wall_couette_twin_is_stated_in_metres_per_second_in_an_si_case() -> (
    None
):
    run_cfg = compose_case(
        "ibm/thermal_couette_link_wall", [*_scaled_plates(), HALFWAY_TOP]
    )
    solver, discretization = build_solver(run_cfg)
    speed = _case_speed(solver)
    walls = present(kinetic_solver_of(solver).obstacles.walls)

    rollout_from_case_initialize(solver, run_cfg, discretization, steps=1)

    by_id = {
        str(bound.geometry.control_id): bound.wall_velocity
        for bound in walls.bound_obstacles
    }
    assert by_id["top"] is not None
    assert float(by_id["top"].reshape(-1)[0]) == pytest.approx(
        speed * SI_SCALED_STEP / SI_SCALED_CELL, rel=RTOL
    )


@pytest.mark.parametrize("case", ["ibm/thermal_couette", "ibm/thermal_conduction"])
def test_the_couette_reference_length_is_the_gap_in_the_case_length_units(
    case: str,
) -> None:
    """The gap is measured in cells and the reference length is in metres."""
    solver, _ = build_solver(compose_case(case, _scaled_plates()))
    solver = kinetic_solver_of(solver)
    bottom = _couette_plate_geometry(solver, control_id="bottom")
    top = _couette_plate_geometry(solver, control_id="top")
    y_bottom, y_top = couette_gap(bottom, top)
    parameters = present(present(solver.physics).physics_parameters)

    assert float(present(parameters.reference).length) == pytest.approx(
        (y_top - y_bottom) * SI_SCALED_CELL, rel=RTOL
    )
