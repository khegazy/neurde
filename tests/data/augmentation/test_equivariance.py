# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The symmetries augmentation samples are symmetries of the real solver:
`neurde/data/augmentation` against `neurde/solver/lbm`.

Stepping a moved state gives the moved stepped state, for every field the rollout records
(populations, observables, the vorticity, the stabilizer's scale), each moved by its own law.
This is the claim ``BasePhysics.preserves_geometry`` makes, tested per physics; a physics
that does not hold it is refused by the augmentation, and the test that says which
physics claim it is the list below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
from neurde.data.augmentation import observable_law
from neurde.lattice.isometry import Isometry, Law
from neurde.physics_schemes.registry import PHYSICS_REGISTRY, get_physics_class
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import apply_periodic_box, compose_case
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_populations_and_observables,
)

pytestmark = pytest.mark.usefixtures("float64_default")

STEPS = 6
CLOCK = frozenset({"time", "time_index", "dt", "time_convection"})
TOLERANCE = 1e-9
"""Relative, to the largest value of the field: rounding of a reordered lattice sum, and
the entropic root of the stabilizer, which is found to a tolerance of its own."""

ELEMENTS = [
    pytest.param(Isometry((1, 0), (1, -1), (3, 5)), id="quarter-turn-shift"),
    pytest.param(Isometry((0, 1), (-1, 1), (0, 0)), id="mirror-x"),
    pytest.param(Isometry((1, 0), (-1, -1), (2, 0)), id="other-quarter-turn"),
    pytest.param(Isometry((0, 1), (1, -1), (4, 1)), id="mirror-y-shift"),
]


@dataclass(frozen=True)
class Rollout:
    populations: dict[str, torch.Tensor]
    observables: dict[str, torch.Tensor]
    nodes: torch.Tensor


def _state(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A density and velocity with no symmetry of their own, so no element leaves the
    state unchanged and a wrong law cannot hide in a symmetric state."""
    x = torch.arange(n, dtype=torch.float64)
    grid_x, grid_y = torch.meshgrid(x, x, indexing="ij")
    k = 2.0 * math.pi / n
    density = (
        1.0 + 0.01 * torch.sin(k * grid_x) * torch.cos(2.0 * k * grid_y)
    ).reshape(1, 1, n, n)
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[0, 0] = 0.05 * torch.sin(k * grid_x) * torch.cos(k * grid_y)
    velocity[0, 1] = -0.05 * torch.cos(k * grid_x) * torch.sin(2.0 * k * grid_y)
    return density, velocity


# One case per physics that claims `preserves_geometry`: its physics type, and how to
# build a small periodic solver of it.
ISOTHERMAL = "taylor_green_vortex/Re-50k_Ma-1en1"
THERMAL = "sod/subsonic"
CASES = {
    "weakly_compressible_isothermal_fluids": ISOTHERMAL,
    "compressible_fluids": THERMAL,
}
N = 16


def _rollout(case: str, density: torch.Tensor, velocity: torch.Tensor) -> Rollout:
    if case == ISOTHERMAL:
        solver = fresh_solver_for(
            case,
            f"++case.discretization.spatial.grid=[{N},{N}]",
            f"++case.discretization.temporal.grid={STEPS}",
        )
    else:
        run_cfg = compose_case(case)
        apply_periodic_box(run_cfg, (N, N), steps=STEPS)
        solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, solver.lattice.reference_temperature),
    }
    populations, recorded = rollout_populations_and_observables(
        solver, observables, steps=STEPS, equilibrium_start=True
    )
    return Rollout(
        populations,
        recorded,
        torch.tensor(solver.lattice.spec.nodes, dtype=torch.float64),
    )


@pytest.fixture(scope="module", params=sorted(CASES))
def base(request: pytest.FixtureRequest) -> tuple[str, Rollout]:
    """The rollout of the asymmetric state of one physics' periodic box."""
    case = CASES[request.param]
    return case, _rollout(case, *_state(N))


def test_every_physics_that_claims_the_symmetries_is_tested_here() -> None:
    get_physics_class(next(iter(CASES)))  # loads every physics plugin
    claiming = {
        name
        for name in sorted(PHYSICS_REGISTRY)
        if get_physics_class(name).preserves_geometry
    }

    assert claiming == set(CASES)


@pytest.mark.parametrize("isometry", ELEMENTS)
def test_stepping_a_moved_state_is_moving_the_stepped_state(
    base: tuple[str, Rollout], isometry: Isometry
) -> None:
    case, reference = base
    density, velocity = _state(N)

    moved = _rollout(
        case,
        isometry.move(density, Law.SCALAR, channel_dim=1),
        isometry.move(velocity, Law.VECTOR, channel_dim=1),
    )

    errors: dict[str, float] = {}
    for name, value in reference.observables.items():
        if name in CLOCK or value.ndim < 4:
            continue
        law = observable_law(name, value.shape[1], 2)
        expected = isometry.move(value, law, channel_dim=1)
        errors[name] = _relative_error(expected, moved.observables[name])
    for name, value in reference.populations.items():
        expected = isometry.move(
            value, Law.POPULATION, channel_dim=1, nodes=reference.nodes
        )
        errors[f"{name} (population)"] = _relative_error(
            expected, moved.populations[name]
        )
    assert {"velocity", "density"} <= set(errors)
    assert max(errors.values()) < TOLERANCE, errors


def _relative_error(expected: torch.Tensor, got: torch.Tensor) -> float:
    return float((expected - got).abs().max() / expected.abs().max().clamp_min(1e-30))


FORCED_3D = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d"
N3 = 8
STEPS3 = 4
ELEMENTS_3D = [
    pytest.param(Isometry((1, 2, 0), (1, -1, 1), (2, 0, 5)), id="cyclic-mirror-shift"),
    pytest.param(
        Isometry((2, 1, 0), (-1, 1, -1), (0, 3, 0)), id="exchange-two-mirrors"
    ),
    pytest.param(Isometry((0, 2, 1), (1, 1, -1), (1, 1, 1)), id="exchange-one-mirror"),
]


def _state_3d() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.arange(N3, dtype=torch.float64)
    grid = torch.meshgrid(x, x, x, indexing="ij")
    k = 2.0 * math.pi / N3
    gx, gy, gz = (k * g for g in grid)
    density = (1.0 + 0.01 * torch.sin(gx) * torch.cos(2 * gy) * torch.sin(gz)).reshape(
        1, 1, N3, N3, N3
    )
    velocity = torch.zeros(1, 3, N3, N3, N3, dtype=torch.float64)
    velocity[0, 0] = 0.03 * torch.sin(gx) * torch.cos(gy) * torch.cos(2 * gz)
    velocity[0, 1] = -0.02 * torch.cos(gx) * torch.sin(2 * gy)
    velocity[0, 2] = 0.01 * torch.sin(2 * gx) * torch.cos(gz)
    return density, velocity


def _rollout_3d(density: torch.Tensor, velocity: torch.Tensor) -> Rollout:
    solver = fresh_solver_for(
        FORCED_3D,
        f"++case.discretization.spatial.grid=[{N3},{N3},{N3}]",
        f"++case.discretization.temporal.grid={STEPS3}",
    )
    solver = kinetic_solver_of(solver)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, solver.lattice.reference_temperature),
    }
    populations, recorded = rollout_populations_and_observables(
        solver, observables, steps=STEPS3, equilibrium_start=True
    )
    return Rollout(
        populations,
        recorded,
        torch.tensor(solver.lattice.spec.nodes, dtype=torch.float64),
    )


@pytest.mark.parametrize("isometry", ELEMENTS_3D)
def test_a_linearly_forced_3d_box_steps_equivariantly_with_an_axial_vorticity(
    isometry: Isometry,
) -> None:
    """D3Q27 under the signed permutations of three axes, with the linear forcing the
    augmentation allows: the vorticity is an axial vector, the force isotropic."""
    density, velocity = _state_3d()
    reference = _rollout_3d(density, velocity)

    moved = _rollout_3d(
        isometry.move(density, Law.SCALAR, channel_dim=1),
        isometry.move(velocity, Law.VECTOR, channel_dim=1),
    )

    assert reference.observables["vorticity"].shape[1] == 3
    for name in ("velocity", "vorticity", "pressure"):
        value = reference.observables[name]
        law = observable_law(name, value.shape[1], 3)
        assert (
            _relative_error(
                isometry.move(value, law, channel_dim=1), moved.observables[name]
            )
            < TOLERANCE
        ), name
    assert (
        _relative_error(
            isometry.move(
                reference.populations["F"],
                Law.POPULATION,
                channel_dim=1,
                nodes=reference.nodes,
            ),
            moved.populations["F"],
        )
        < TOLERANCE
    )
