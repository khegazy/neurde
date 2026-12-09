# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The free-slip wall (`...walls.conditions.free_slip`): mirror reflection of the
populations at halfway links, on a hand-made grid so each node's neighbours are
known."""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.solver.lbm.boundaries.walls.conditions.free_slip import FreeSlip
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.physics import lattice

D2Q9 = lattice("D2Q9")
LINKS = [tuple(int(v) for v in row) for row in D2Q9.integer_links]


def channel(cx: int, cy: int) -> int:
    return LINKS.index((cx, cy))


def _populations(shape: tuple[int, int]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    return torch.rand(1, 9, *shape, generator=generator, dtype=torch.float64) + 0.5


def _bounce_back(dist: torch.Tensor, solid: torch.Tensor) -> torch.Tensor:
    links = extract_fluid_solid_links(
        solid, D2Q9.integer_links, opposite=D2Q9.opposite_channels
    )
    return halfway_bounce_back_post_stream(dist, links)


def test_a_flat_wall_reverses_the_normal_and_keeps_the_tangential_component() -> None:
    """
    Below the wall at row 0, a node's unknowns are the channels with ``c_y = +1``.

    The mirror image of the population that left along ``(+1, -1)`` into the wall
    comes back along ``(+1, +1)`` (the tangential ``c_x`` is kept), read where it
    landed, the cell in front of the node; bounce-back would reverse ``c_x`` too.
    """
    solid = torch.zeros(10, 6, dtype=torch.bool)
    solid[:, 0] = True
    dist = _populations((10, 6))

    out = FreeSlip.build(solid, solid, D2Q9).apply(dist)

    node, face = (4, 1), (4, 0)
    for into, source in [
        ((0, 1), (0, -1)),
        ((1, 1), (1, -1)),
        ((-1, 1), (-1, -1)),
    ]:
        assert (
            out[0, channel(*into), node[0], node[1]]
            == dist[0, channel(*source), face[0], face[1]]
        )


def test_a_wall_conserves_the_mass_it_reflects_at_steps_corners_and_tips() -> None:
    """
    Every population a wall hands back is one the solid cells received, each once:

    the fluid's total after the wall equals bounce-back's, which is a permutation, on a
    geometry with a flat run, a step, a concave corner and a one-cell tip.
    """
    solid = torch.zeros(14, 10, dtype=torch.bool)
    solid[:, 0] = True
    solid[0, :] = True
    solid[1:6, 1] = True
    solid[6:9, 1:3] = True
    solid[11, 4] = True
    solid[11:13, 8:] = True
    dist = _populations((14, 10))

    out = FreeSlip.build(solid, solid, D2Q9).apply(dist)

    fluid = ~solid
    torch.testing.assert_close(
        out[:, :, fluid].sum(),
        _bounce_back(dist, solid)[:, :, fluid].sum(),
        rtol=1e-14,
        atol=0,
    )
    assert not torch.equal(out, _bounce_back(dist, solid))


def test_a_channel_whose_neighbour_along_the_wall_is_solid_bounces_back() -> None:
    """
    Mirroring a diagonal unknown swaps it with the one the neighbour along the wall has,
    so it needs that neighbour fluid.

    The channel that comes out of the corner
    cell of a concave corner, and the one that comes from past the end of a run, have
    none: they take the bounce-back partner. Their siblings along the wall still
    mirror.
    """
    solid = torch.zeros(10, 8, dtype=torch.bool)
    solid[0, :] = True
    solid[:, 0] = True
    solid[6:, 1] = True
    dist = _populations((10, 8))

    out = FreeSlip.build(solid, solid, D2Q9).apply(dist)
    bounced = _bounce_back(dist, solid)

    for node, into in [((1, 1), (1, 1)), ((5, 1), (-1, 1))]:
        got = out[0, channel(*into), node[0], node[1]]
        assert got == bounced[0, channel(*into), node[0], node[1]]
    assert out[0, channel(1, 1), 5, 1] != bounced[0, channel(1, 1), 5, 1]


def test_only_the_cells_of_its_own_obstacle_are_reflected() -> None:
    """A node next to two obstacles has the unknowns of each: this wall hands back the
    ones whose source it owns and leaves the rest."""
    solid = torch.zeros(10, 6, dtype=torch.bool)
    solid[:, 0] = True
    solid[:, 5] = True
    bottom = solid.clone()
    bottom[:, 5] = False
    dist = _populations((10, 6))

    out = FreeSlip.build(bottom, solid, D2Q9).apply(dist)

    top_row = (slice(None), slice(None), slice(None), 4)
    torch.testing.assert_close(out[top_row], dist[top_row])


def test_a_free_slip_wall_is_a_d2q9_wall() -> None:
    solid = torch.zeros(6, 6, 6, dtype=torch.bool)
    solid[:, :, 0] = True

    with pytest.raises(NotImplementedError, match="D2Q9"):
        FreeSlip.build(solid, solid, lattice("D3Q27"))


@pytest.mark.parametrize(
    "setting",
    [
        {"geometry": "bouzidi"},
        {"reconstruction": "grad"},
        {"apply_ladd_correction": True},
    ],
)
def test_free_slip_is_a_halfway_reflection_and_nothing_else(
    setting: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="free_slip"):
        WallConditionConfig(momentum="free_slip", **setting)  # ty: ignore[invalid-argument-type]
