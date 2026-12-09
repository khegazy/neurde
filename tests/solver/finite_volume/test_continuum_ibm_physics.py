# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Continuum-IBM obstacles on the finite-volume step of the physics with no energy
population (weakly compressible and shallow water): the obstacle's force, its blanked
reservoir, and the thermal modes those physics refuse."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
from neurde.config.physics.shallow_water import ShallowWaterParameters
from neurde.solver.base import BaseSolver
from tests.support.cases import compose_case
from tests.support.conformance_cells import GRID
from tests.support.ibm import ibm_manager
from tests.support.solvers import (
    build_solver,
    flow_literal,
    rollout_from_case_initialize,
)

SIDE = 40
CENTER = SIDE // 2
RADIUS = 5.0
STEPS = 40

# (case, the mass the physics records, overrides that make a cell one length unit)
PHYSICS = {
    "weakly_compressible": (
        "testing/finite_volume_weakly_compressible_2d",
        "density",
        (f"++case.discretization.spatial.length=[{SIDE}.0,{SIDE}.0]",),
    ),
    "shallow_water": (
        "shallow_water/finite_volume_wave",
        "height",
        (f"++case.discretization.spatial.length=[{SIDE}.0,{SIDE}.0]",),
    ),
}


def obstacle(**ibm: object) -> str:
    return "++case.obstacles=" + flow_literal(
        [
            {
                "kind": "Cylinder",
                "enforcement": "continuum_ibm",
                "center": [CENTER, CENTER],
                "radius": RADIUS,
                "ibm": ibm,
            }
        ]
    )


def run(
    physics: str, ibm: dict[str, object] | None, *extra: str, steps: int = STEPS
) -> tuple[BaseSolver, dict[str, torch.Tensor]]:
    """*physics* with one cylinder (or none) stepped *steps* steps: the solver and the
    recorded observables."""
    case, _, lengths = PHYSICS[physics]
    overrides: Sequence[str] = [GRID, *lengths, *extra]
    if ibm is not None:
        overrides = [*overrides, obstacle(**ibm)]
    config = compose_case(case, overrides)
    solver, discretization = build_solver(config)
    _, observables = rollout_from_case_initialize(
        solver, config, discretization, steps=steps
    )
    return solver, observables


def distance_from_the_obstacle() -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    return ((x - CENTER) ** 2 + (y - CENTER) ** 2).double().sqrt()


def mean_speed(observables: dict[str, torch.Tensor], where: torch.Tensor) -> float:
    speed = observables["velocity"][-1, :, -1].pow(2).sum(0).sqrt()
    return float(speed[where].mean())


@pytest.mark.parametrize(
    "physics",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "shallow_water" else name
        for name in PHYSICS
    ],
)
@pytest.mark.parametrize("interior", ["fluid", "volume_forced", "blanked"])
def test_a_no_slip_obstacle_slows_the_fluid_it_sits_in(
    physics: str, interior: str
) -> None:
    _, mass, _ = PHYSICS[physics]
    inside = distance_from_the_obstacle() < RADIUS - 1.0

    _, free = run(physics, None)
    _, held = run(physics, {"interior": interior})

    assert all(torch.isfinite(v).all() for v in held.values())
    assert mean_speed(held, inside) < 0.9 * mean_speed(free, inside)


@pytest.mark.parametrize(
    "physics",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "shallow_water" else name
        for name in PHYSICS
    ],
)
def test_a_blanked_obstacle_leaves_the_flow_outside_it_as_it_is_without_the_obstacle(
    physics: str,
) -> None:
    """The reservoir is at rest at the reference state, so a wave far from the obstacle
    does not feel it: a reservoir holding another temperature than the physics' own
    makes the shallow layer blow up within six steps."""
    outside = distance_from_the_obstacle() > 2 * RADIUS
    _, free = run(physics, None)
    _, blanked = run(physics, {"interior": "blanked"})

    torch.testing.assert_close(
        mean_speed(blanked, outside), mean_speed(free, outside), rtol=0.05, atol=0.0
    )


def test_a_blanked_shallow_water_reservoir_holds_the_reference_depth() -> None:
    depth = 2.0
    solver, observables = run(
        "shallow_water",
        {"interior": "blanked"},
        f"++case.physics.parameters.reference.height={depth}",
        steps=10,
    )
    parameters = compose_case(PHYSICS["shallow_water"][0]).case.physics.parameters
    assert isinstance(parameters, ShallowWaterParameters)

    (held,) = ibm_manager(solver).obstacles
    assert held.fixed_region is not None
    assert held.fixed_region.density == depth
    solid = held.fixed_region.mask
    torch.testing.assert_close(
        observables["height"][-1, 0, -1][solid],
        torch.full((int(solid.sum()),), depth, dtype=torch.float64),
        rtol=0.0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        observables["temperature"][-1, 0, -1][solid],
        torch.full(
            (int(solid.sum()),), parameters.gravity * depth / 2, dtype=torch.float64
        ),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("physics", PHYSICS)
def test_a_reservoir_with_no_energy_population_holds_no_temperature(
    physics: str,
) -> None:
    solver, _ = run(physics, {"interior": "blanked"}, steps=1)

    (held,) = ibm_manager(solver).obstacles
    assert held.fixed_region is not None
    assert held.fixed_region.temperature is None


@pytest.mark.parametrize("physics", PHYSICS)
@pytest.mark.parametrize(
    "thermal", ["t_passive", "isothermal", "hybrid_neumann", "hybrid_dirichlet"]
)
def test_a_thermal_obstacle_is_refused_where_there_is_no_energy_to_exchange(
    physics: str, thermal: str
) -> None:
    case, _, lengths = PHYSICS[physics]
    config = compose_case(
        case,
        [GRID, *lengths, obstacle(thermal=thermal, wall_temperature=0.2)],
    )

    with pytest.raises(ValueError, match="energy population"):
        build_solver(config)
