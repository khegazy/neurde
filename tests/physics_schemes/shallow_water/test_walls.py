# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Shallow water with walls: a wall is solid cells the force and ``Phi`` read mirror images in
(`neurde.utils.differences.mirrored`), and the populations reflect
at its links (no-slip bounce-back, or `free_slip`)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.geometry import Box
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.physics.base import LBMPhysics
from tests.support.assertions import narrow
from tests.support.contexts import CPU64
from tests.support.lbm import lbm_solver
from tests.support.obstacles import case_obstacles
from tests.support.solvers import fresh_solver_for, rollout_from_observables

SLIPS = ["free_slip", "stationary_noslip"]
VISCOSITY = (
    "~case.physics.parameters.reynolds",
    "+case.physics.parameters.kinematic_viscosity=0.01",
)
"""A viscosity stated, not a Reynolds number: the Reynolds number is of the domain's
length, so a box and a periodic domain of twice its length would not share one."""


def _wall(low: list[int], high: list[int], momentum: str, extra: str = "") -> str:
    return (
        f"{{kind: Box, enforcement: link_wall, low: {low}, high: {high}, "
        f"wall: {{type: solid_wall, momentum: {momentum}{extra}}}}}"
    )


def _walled(grid: tuple[int, int], obstacles: list[str]) -> BaseSolver:
    return fresh_solver_for(
        "testing/minimal_swe",
        f"case.discretization.spatial.grid={list(grid)}".replace(" ", ""),
        *VISCOSITY,
        "~case.boundary_conditions",
        "+case.boundary_conditions={}",
        f"+case.obstacles=[{', '.join(obstacles)}]",
    )


def _rollout(
    solver: BaseSolver, height: torch.Tensor, velocity: torch.Tensor, steps: int
):
    shape = height.shape
    return rollout_from_observables(
        solver,
        {
            "height": height,
            "velocity": velocity,
            "temperature": torch.ones(shape, dtype=torch.float64),
        },
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )


@pytest.mark.parametrize("momentum", SLIPS)
def test_a_flat_wall_is_the_symmetry_plane_of_a_periodic_standing_wave(
    momentum: str,
) -> None:
    """
    A standing wave in a box of ``L`` cells between two walls is the mirror-symmetric
    wave of a periodic domain of ``2 L`` cells, whose symmetry planes are the walls: the
    two runs agree to rounding, step after step (``y`` is uniform, where the diagonal
    channels of a no-slip wall and of a mirror coincide).

    It pins the ghost cells' values and parities, the seed of the populations (it reads
    the walls before the first step) and the reflection of every channel.
    """
    nx, ny, steps, amplitude = 16, 5, 40, 0.01
    length = nx - 2
    box = _walled(
        (nx, ny),
        [
            _wall([0, 0], [0, ny - 1], momentum),
            _wall([nx - 1, 0], [nx - 1, ny - 1], momentum),
        ],
    )
    periodic = fresh_solver_for(
        "testing/minimal_swe",
        f"case.discretization.spatial.grid=[{2 * length},{ny}]",
        *VISCOSITY,
    )
    cells = torch.arange(nx, dtype=torch.float64) - 0.5
    inside = torch.zeros(nx, dtype=torch.float64)
    inside[1 : nx - 1] = 1.0
    in_box = 1.0 + amplitude * (torch.cos(math.pi * cells / length) * inside).reshape(
        1, 1, nx, 1
    ).expand(1, 1, nx, ny)
    around = torch.arange(2 * length, dtype=torch.float64) + 0.5
    in_ring = 1.0 + amplitude * torch.cos(math.pi * around / length).reshape(
        1, 1, -1, 1
    ).expand(1, 1, 2 * length, ny)

    walled = _rollout(
        box, in_box.clone(), torch.zeros(1, 2, nx, ny, dtype=torch.float64), steps
    )
    ring = _rollout(
        periodic,
        in_ring.clone(),
        torch.zeros(1, 2, 2 * length, ny, dtype=torch.float64),
        steps,
    )

    for name in ("height", "velocity"):
        torch.testing.assert_close(
            walled[name][0, :, :, 1 : nx - 1],
            ring[name][0, :, :, :length],
            rtol=0,
            atol=1e-13,
        )


def test_a_free_slip_wall_does_not_slow_the_flow_along_it_and_a_no_slip_one_does() -> (
    None
):
    """Uniform flow along a channel's walls: free-slip leaves it exactly as it is (the
    wall has no shear), no-slip takes the fluid next to the wall down towards it."""
    n, speed, steps = 16, 0.02, 40
    deviation = {}
    for momentum in SLIPS:
        solver = _walled(
            (n, n),
            [
                _wall([0, 0], [n - 1, 0], momentum),
                _wall([0, n - 1], [n - 1, n - 1], momentum),
            ],
        )
        velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
        velocity[:, 0] = speed
        out = _rollout(
            solver, torch.ones(1, 1, n, n, dtype=torch.float64), velocity, steps
        )
        deviation[momentum] = float(
            (out["velocity"][0, 0, :, :, 1] - speed).abs().max()
        )

    assert deviation["free_slip"] < 1e-14
    assert deviation["stationary_noslip"] > 1e-3


@pytest.mark.parametrize("momentum", SLIPS)
def test_a_staircase_obstacle_in_a_closed_box_conserves_mass(momentum: str) -> None:
    """Corners, steps and a curved obstacle: the walls are exact permutations of the
    lost populations, so the fluid's mass moves only through them, and the run stays
    finite."""
    nx, ny = 40, 24
    solver = _walled(
        (nx, ny),
        [
            _wall([0, 0], [nx - 1, 0], momentum),
            _wall([0, ny - 1], [nx - 1, ny - 1], momentum),
            _wall([0, 1], [0, ny - 2], momentum),
            _wall([nx - 1, 1], [nx - 1, ny - 2], momentum),
        ]
        + [
            "{kind: Cylinder, enforcement: link_wall, center: [14, 12], radius: 4, "
            f"wall: {{type: solid_wall, momentum: {momentum}}}}}"
        ],
    )
    height = torch.ones(1, 1, nx, ny, dtype=torch.float64)
    height[..., 20:26, 8:16] += 0.02
    out = _rollout(solver, height, torch.zeros(1, 2, nx, ny, dtype=torch.float64), 60)

    manager = lbm_solver(solver).obstacles.walls
    assert manager is not None and manager.solid_mask is not None
    fluid = ~manager.solid_mask
    mass = (out["height"][0, 0] * fluid).sum(dim=(1, 2))
    assert bool(torch.isfinite(out["height"][0, 0][:, fluid]).all())
    torch.testing.assert_close(mass, mass[0].expand_as(mass), rtol=1e-13, atol=0)


def _obstacle(wall: Mapping[str, str] | None = None) -> Box:
    return Box(
        [0, 0],
        [0, 7],
        (8, 8),
        CPU64,
        WallConditionConfig.model_validate(wall or {}),
    )


@pytest.mark.parametrize(
    "wall",
    [
        {"momentum": "stationary_noslip"},
        {"momentum": "free_slip"},
    ],
)
def test_the_physics_takes_a_stationary_halfway_solid_wall(
    wall: dict[str, str],
) -> None:
    physics = narrow(
        kinetic_solver_of(fresh_solver_for("testing/minimal_swe")).physics, LBMPhysics
    )
    refused = None
    try:
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_obstacles(_obstacle(wall)),
            decomposed=False,
            conditions=(),
        )
    except NotImplementedError as error:
        refused = error
    assert refused is None


@pytest.mark.parametrize(
    "wall",
    [
        {"type": "fixed_equilibrium"},
        {"interior": "fixed_equilibrium"},
        {"geometry": "bouzidi"},
        {"reconstruction": "grad"},
    ],
)
def test_the_physics_refuses_a_wall_it_has_no_mirror_image_for(
    wall: dict[str, str],
) -> None:
    physics = narrow(
        kinetic_solver_of(fresh_solver_for("testing/minimal_swe")).physics, LBMPhysics
    )
    with pytest.raises(NotImplementedError, match="solid_wall"):
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_obstacles(_obstacle(wall)),
            decomposed=False,
            conditions=(),
        )
