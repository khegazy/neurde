# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`BouzidiContext.fractions_for`: the fractions that an obstacle cuts, as the solver
stores them.

The obstacle cuts its links in float64 (`BaseObstacle.link_fractions`, tested in
`tests/obstacles/test_link_fractions.py`). The context reads the fluid node and the step of
each link, clamps the fractions to ``(0, 1]`` and stores them in the precision of the run.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.geometry import Airfoil, BaseObstacle, RigidWall
from neurde.solver.lbm.boundaries.walls.bouzidi import BouzidiContext
from neurde.solver.lbm.boundaries.walls.links import extract_fluid_solid_links
from tests.support.contexts import CPU64
from tests.support.obstacles import link_vectors
from tests.support.physics import lattice

CPU = torch.device("cpu")
WALL = WallConditionConfig(type="solid_wall")
D2Q9 = lattice("D2Q9").integer_links
D3Q27 = lattice("D3Q27").integer_links


def context(units: torch.Tensor, dtype: torch.dtype = torch.float64) -> BouzidiContext:
    return BouzidiContext(
        device=CPU, dtype=dtype, units=units, domain_decomposition=None
    )


class Slab(BaseObstacle):
    """
    An obstacle that this test file defines: a slab of whole cells whose wall is at a
    fraction that the test sets. It implements ``link_fractions`` and nothing else of the
    solver's.
    """

    def __init__(self, grid: tuple[int, int], fraction: float) -> None:
        super().__init__(spatial_grid=grid, numeric=CPU64, boundary_spec=WALL)
        self.fraction = fraction
        self.create_mask()

    def create_mask(self) -> None:
        self.mask = torch.zeros(self.spatial_grid, dtype=torch.bool)
        self.mask[4:8, 3:9] = True

    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        return torch.full_like(nodes[:, 0], self.fraction)


def test_the_context_stores_the_fractions_that_an_airfoil_cuts() -> None:
    grid = (160, 100)
    body = Airfoil("2412", 60, [40.3, 50.2], grid, CPU64, WALL, angle_of_attack_deg=4.0)
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)

    q = context(D2Q9).fractions_for(body, links)

    assert links.n_links > 100
    torch.testing.assert_close(q, body.link_fractions(nodes, step))


def test_the_context_gives_a_3d_obstacle_the_three_components_of_each_step() -> None:
    grid = (50, 36, 10)
    body = Airfoil("0012", 24, [12.0, 18.0, 4.5], grid, CPU64, WALL, span=5.4)
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, grid)

    q = context(D3Q27).fractions_for(body, links)

    torch.testing.assert_close(q, body.link_fractions(nodes, step))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_the_context_clamps_the_fractions_and_stores_them_in_the_run_precision(
    dtype,
) -> None:
    low = Slab((12, 12), 0.0)
    high = Slab((12, 12), 3.0)
    links = extract_fluid_solid_links(low.mask, D2Q9, periodic=False)

    q_low = context(D2Q9, dtype).fractions_for(low, links)
    q_high = context(D2Q9, dtype).fractions_for(high, links)

    assert q_low.dtype == dtype
    assert float(q_low.max()) < 1e-30
    assert bool((q_high == 1.0).all())
    assert q_low.shape == (links.n_links,)


def test_a_new_obstacle_that_cuts_its_links_gets_interpolated_bounce_back() -> None:
    """The solver names no obstacle: an obstacle that implements ``link_fractions`` is enough."""
    body = Slab((12, 12), 0.3)
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)

    body_context = context(D2Q9)
    body_context.assign_fractions(body, links)

    assert links.link_fraction is not None
    assert bool((links.link_fraction == 0.3).all())


def test_an_empty_link_set_has_no_fractions() -> None:
    links = extract_fluid_solid_links(torch.zeros((8, 8), dtype=torch.bool), D2Q9)

    q = context(D2Q9).fractions_for(Slab((8, 8), 0.5), links)

    assert q.shape == (0,)


def test_an_obstacle_that_does_not_cut_links_is_refused() -> None:
    wall = RigidWall(
        axis=0,
        position=5,
        start=0,
        end=8,
        spatial_grid=(16, 16),
        numeric=CPU64,
        boundary_spec=WALL,
    )
    links = extract_fluid_solid_links(Slab((16, 16), 0.5).mask, D2Q9, periodic=False)

    with pytest.raises(TypeError, match="RigidWall"):
        context(D2Q9).fractions_for(wall, links)
