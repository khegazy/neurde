# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The link-wall manager (`...boundaries.walls.manager`) on a real solver: its post- stream
pass, the interior reset, and how it follows an obstacle that moves.

The solver is the stationary link-wall cylinder, shrunk; an obstacle is moved through
the manager's own control-pose entry.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.obstacles.geometry import Cylinder
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.boundaries.walls.bouzidi import (
    bouzidi_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    IsothermalWall,
)
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.manager import WallManager
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.ibm import cylinder_ibm_solver, lattice_fields, with_energy
from tests.support.lbm import bound_geometry, lbm_solver
from tests.support.solvers import fresh_solver_for

LINK_WALL = "ibm/cylinder_link_wall"
PLAIN_WALL = (
    "~case.obstacles.0.wall",
    "+case.obstacles.0.wall={type: solid_wall, momentum: stationary_noslip, "
    "thermal: isothermal}",
)
HALFWAY_PASSIVE = (
    "case.obstacles.0.wall.thermal=none",
    "case.obstacles.0.wall.reconstruction=halfway",
)


def _wall_solver(
    grid: tuple[int, int],
    *,
    radius: float = 2.0,
    center: tuple[float, float] | None = None,
    wall: tuple[str, ...] = HALFWAY_PASSIVE,
) -> BaseSolver:
    return cylinder_ibm_solver(
        case=LINK_WALL, grid=grid, radius=radius, center=center, extra=wall
    )


def _manager(solver: BaseSolver) -> WallManager:
    manager = lbm_solver(solver).obstacles.walls
    assert manager is not None
    return manager


def _populations(grid: tuple[int, int], *, seed: int, labels: str = "FG") -> Fields:
    generator = torch.Generator().manual_seed(seed)
    dists = {
        label: torch.rand(1, 9, *grid, generator=generator, dtype=torch.float64) + 0.1
        for label in labels
    }
    return lattice_fields(grid, velocity=[0.0, 0.0], dists=dists)


def _bounce_back(solver: BaseSolver, populations: torch.Tensor) -> torch.Tensor:
    """Halfway bounce-back of *populations* on the links of the obstacle's current
    mask."""
    obstacle = _manager(solver).bound_obstacles[0].geometry
    links = extract_fluid_solid_links(
        obstacle.mask, lbm_solver(solver).lattice.integer_links
    )
    return halfway_bounce_back_post_stream(populations, links)


def test_solid_wall_defaults_to_halfway_bounce_back_on_both_populations() -> None:
    """A wall that states no reconstruction is plain halfway bounce-back, with an open
    interior and no analytic wall equilibria: the fluid side is exactly the
    bounce-back of what streamed in, the solid cells are left alone."""
    grid = (12, 12)
    solver = _wall_solver(grid, radius=2.0, wall=PLAIN_WALL)
    manager = _manager(solver)
    fields = _populations(grid, seed=0, labels="FG")
    streamed = {name: dist.clone() for name, dist in fields.dists.items()}
    solid = manager.bound_obstacles[0].geometry.mask

    out = manager.apply_post_stream(lbm_solver(solver), fields).dists

    for name, dist in streamed.items():
        torch.testing.assert_close(
            out[name][:, :, ~solid], _bounce_back(solver, dist)[:, :, ~solid]
        )
        assert torch.equal(out[name][:, :, solid], dist[:, :, solid])


def test_a_bouzidi_wall_interpolates_to_the_degree_its_spec_states() -> None:
    """The degree of ``interpolation_degree`` reaches the wall: the fluid side is the
    interpolated bounce-back of that degree on the obstacle's links, and not the linear
    one."""
    grid = (16, 16)
    bouzidi = ("++case.obstacles.0.wall.geometry=bouzidi",)
    solver = _wall_solver(
        grid,
        radius=3.3,
        wall=(
            *HALFWAY_PASSIVE,
            *bouzidi,
            "++case.obstacles.0.wall.interpolation_degree=2",
        ),
    )
    manager = _manager(solver)
    solver = lbm_solver(solver)
    fields = _populations(grid, seed=3)
    streamed = fields.dists["F"].clone()
    solid = manager.bound_obstacles[0].geometry.mask
    links = manager.bound_obstacles[0].links
    assert links is not None
    units = solver.lattice.integer_links.to(torch.float64)

    out = manager.apply_post_stream(solver, fields).dists["F"]

    quadratic = bouzidi_link_post_stream(streamed, links, lattice_units=units, degree=2)
    linear = bouzidi_link_post_stream(streamed, links, lattice_units=units, degree=1)
    torch.testing.assert_close(out[:, :, ~solid], quadratic[:, :, ~solid])
    assert not torch.allclose(quadratic[:, :, ~solid], linear[:, :, ~solid])


def test_fixed_equilibrium_interior_is_reset_after_the_link_bounce_back() -> None:
    """The link reads the streamed solid endpoint before the interior is replaced by the
    equilibrium, so the reset does not propagate the streamed value."""
    grid = (12, 12)
    solver = _wall_solver(grid)
    solver = lbm_solver(solver)
    manager = _manager(solver)
    obstacle = manager.bound_obstacles[0].geometry
    links = extract_fluid_solid_links(obstacle.mask, solver.lattice.integer_links)
    q, qbar = int(links.direction[0]), int(links.opposite[0])
    fluid_flat, solid_flat = int(links.fluid_flat[0]), int(links.solid_flat[0])
    populations = torch.zeros(1, 9, *grid, dtype=torch.float64)
    populations.reshape(1, 9, -1)[0, q, solid_flat] = 7.0
    fields = lattice_fields(grid, velocity=[0.0, 0.0], dists=with_energy(populations))

    out = manager.apply_post_stream(solver, fields)

    assert float(out.dists["F"].reshape(1, 9, -1)[0, qbar, fluid_flat]) == 7.0
    equilibrium = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    torch.testing.assert_close(
        out.dists["F"][:, :, obstacle.mask], equilibrium[:, :, obstacle.mask]
    )


def test_fixed_equilibrium_interior_stays_differentiable() -> None:
    """The reset writes out of place: a loss on the result reaches the density."""
    grid = (12, 12)
    solver = _wall_solver(grid)
    fields = _populations(grid, seed=1)
    density = torch.ones(1, 1, *grid, dtype=torch.float64, requires_grad=True)
    fields.observables["density"] = density
    fields.dists["F"].requires_grad_(True)

    out = _manager(solver).apply_post_stream(lbm_solver(solver), fields)
    (out.dists["F"].sum() + out.observables["density"].sum()).backward()

    assert density.grad is not None
    assert out.dists["F"].grad_fn is not None


def test_links_follow_a_moved_obstacle() -> None:
    """After the pose update the bounce-back is cut on the obstacle's new mask."""
    grid = (16, 16)
    solver = _wall_solver(grid, center=(6.0, 8.0), wall=(*HALFWAY_PASSIVE,))
    solver = lbm_solver(solver)
    manager = _manager(solver)
    bound_geometry(manager, Cylinder).move_to(
        torch.tensor([10.0, 8.0], dtype=torch.float64)
    )
    manager.setup(solver)
    fields = _populations(grid, seed=4)
    streamed = fields.dists["F"].clone()
    fluid = ~bound_geometry(manager, Cylinder).mask

    out = manager.apply_post_stream(solver, fields).dists["F"]

    torch.testing.assert_close(
        out[:, :, fluid], _bounce_back(solver, streamed)[:, :, fluid]
    )


def test_a_frozen_pose_rebuild_matches_a_fresh_setup() -> None:
    """Rebuilding the links of an unmoved obstacle changes nothing a fresh manager would
    not also do."""
    grid = (12, 12)
    first, second = _wall_solver(grid), _wall_solver(grid)
    streamed = _populations(grid, seed=5).dists["F"]

    def apply(solver: BaseSolver) -> torch.Tensor:
        fields = lattice_fields(
            grid, velocity=[0.0, 0.0], dists=with_energy(streamed.clone())
        )
        return _manager(solver).apply_post_stream(lbm_solver(solver), fields).dists["F"]

    before = apply(first)
    _manager(first).setup(lbm_solver(first))

    torch.testing.assert_close(apply(first), before)
    torch.testing.assert_close(apply(second), before)


def _box_wall(thermal: str) -> tuple[str, ...]:
    """One link wall on a single-population case, its wall block carrying *thermal*
    (``""`` leaves the key unwritten)."""
    return (
        "case.discretization.spatial.grid=[16,16]",
        "+case.obstacles=[{kind: Box, enforcement: link_wall, low: [0, 0], "
        "high: [0, 15], wall: {type: solid_wall, momentum: stationary_noslip"
        f"{', ' + thermal if thermal else ''}}}}}]",
    )


@pytest.mark.parametrize("case", ["testing/minimal_weakly", "testing/minimal"])
@pytest.mark.parametrize(
    "thermal",
    [
        "thermal: isothermal",
        "thermal: adiabatic",
        "thermal: robin, reaction_rate: 0.1, equilibrium_temperature: 0.3",
    ],
)
def test_a_thermal_wall_is_refused_on_a_physics_with_no_energy_population(
    case: str, thermal: str
) -> None:
    """The wall policy sets the wall's temperature or heat flux on the energy
    population; without one it used to be built and never applied."""
    with pytest.raises(ValueError, match="has none"):
        fresh_solver_for(case, *_box_wall(thermal))


@pytest.mark.parametrize("case", ["testing/minimal_weakly", "testing/minimal"])
@pytest.mark.parametrize("thermal", ["", "thermal: none"])
def test_a_wall_with_no_thermal_policy_builds_on_a_single_population_physics(
    case: str, thermal: str
) -> None:
    """The unwritten policy is the physics' own, and a physics with no energy
    population has none: the default no longer asks it for a wall temperature."""
    solver = fresh_solver_for(case, *_box_wall(thermal))

    (bound,) = _manager(solver).bound_obstacles
    assert bound.thermal is None


def test_an_unwritten_thermal_policy_is_isothermal_where_there_is_an_energy_population() -> (
    None
):
    """The compressible wall keeps the policy a wall without one has always had."""
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        *_box_wall(""),
    )

    (bound,) = _manager(solver).bound_obstacles
    assert isinstance(bound.thermal, IsothermalWall)
