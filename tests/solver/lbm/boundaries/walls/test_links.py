# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fluid-solid links (`...boundaries.walls.links`): the opposite-direction map and the
links a solid mask and an obstacle cut into the lattice."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.lattice.lattice import opposite_direction_indices
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
    thin_wall_links,
)
from tests.support import strategies as st_k
from tests.support.obstacles import cylinder
from tests.support.physics import lattice


@pytest.mark.property
@given(name=st_k.integer_link_lattice_names())
def test_opposite_direction_is_an_involution_that_negates_the_velocity(
    name: str,
) -> None:
    links = lattice(name).integer_links
    opposite = opposite_direction_indices(links)
    for i in range(links.shape[0]):
        j = int(opposite[i])
        assert torch.equal(links[j], -links[i])
        assert int(opposite[j]) == i


def test_planar_wall_links_start_at_the_first_fluid_layer() -> None:
    solid = torch.zeros(8, 8, dtype=torch.bool)
    solid[:, :3] = True
    links = extract_fluid_solid_links(solid, lattice("D2Q9").integer_links)

    assert links.n_links > 0
    assert bool(links.fluid_mask[:, 3].any())
    assert not bool(links.fluid_mask[:, 2].any())  # solid cells are not fluid links


def test_cylinder_mask_has_links_and_keeps_single_cell_protrusions() -> None:
    obstacle = cylinder([8, 8], 3, grid=(16, 16))
    links = extract_fluid_solid_links(obstacle.mask, lattice("D2Q9").integer_links)

    assert links.n_links > 0
    assert int(obstacle.mask.sum()) >= 20  # no tip deletion


def test_halfway_links_have_no_fractions_to_require() -> None:
    solid = torch.zeros(8, 8, dtype=torch.bool)
    solid[:, :3] = True
    links = extract_fluid_solid_links(solid, lattice("D2Q9").integer_links)

    with pytest.raises(ValueError, match="no link fractions"):
        links.require_link_fraction()

    links.link_fraction = torch.full((links.n_links,), 0.25, dtype=torch.float64)
    assert torch.equal(links.require_link_fraction(), links.link_fraction)


def test_a_thin_wall_links_the_layers_either_side_and_the_channels_that_cross_it() -> (
    None
):
    units = lattice("D2Q9").integer_links
    opposite = opposite_direction_indices(units)

    wall = thin_wall_links(
        axis=0,
        position=3,
        start=1,
        end=5,
        spatial_grid=(8, 8),
        units=units,
        opposite=opposite,
        device=torch.device("cpu"),
    )

    below, above = wall.mask_below.nonzero(), wall.mask_above.nonzero()
    assert below[:, 0].unique().tolist() == [2]
    assert above[:, 0].unique().tolist() == [3]
    assert below[:, 1].tolist() == above[:, 1].tolist() == [1, 2, 3, 4]
    assert (units[wall.vel_positive, 0] > 0).all()
    assert torch.equal(wall.opposite, opposite)


@pytest.mark.parametrize(
    ("grid", "axis", "match"),
    [
        ((8,), 0, "needs a 2D grid"),
        ((6, 6, 6), 0, "needs a 2D grid"),
        ((8, 8), 2, "axis"),
    ],
)
def test_a_thin_wall_refuses_a_grid_that_is_not_2d_and_an_axis_it_has_not(
    grid: tuple[int, ...], axis: int, match: str
) -> None:
    units = lattice("D2Q9").integer_links
    with pytest.raises(ValueError, match=match):
        thin_wall_links(
            axis=axis,
            position=3,
            start=1,
            end=5,
            spatial_grid=grid,
            units=units,
            opposite=opposite_direction_indices(units),
            device=torch.device("cpu"),
        )
