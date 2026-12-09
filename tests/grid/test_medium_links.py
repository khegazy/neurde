# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/grid/medium_links.py`: how far each link goes in a step, and where it leaves its
medium.

The whole cells and the fraction of a cell a link crosses are what the stream is built
from; the cells before the interface a link crosses are the only ones it interpolates a
fraction from.
"""

from __future__ import annotations

import itertools
from typing import Literal

import pytest
import torch
from neurde.grid.medium_links import UNBOUNDED_REACH, MediumLinks
from tests.support.physics import lattice

SCALE = torch.tensor([[[[1.0, 1.5], [2.0, 2.7]]]], dtype=torch.float64)
D2Q9 = lattice("D2Q9")
LINKS = D2Q9.integer_links
assert LINKS is not None
UNIFORM = torch.full((1, 1, 2, 2), 1.5, dtype=torch.float64)


def geometry(
    scale: torch.Tensor,
    region: torch.Tensor | None = None,
    *,
    midpoint_degree: Literal[1, 3] = 1,
) -> MediumLinks:
    """The links of *scale*, in one region unless *region* says more."""
    return MediumLinks(
        scale=scale,
        region=torch.zeros_like(scale, dtype=torch.long) if region is None else region,
        midpoint_degree=midpoint_degree,
    )


def test_a_scale_splits_into_the_whole_cells_and_the_fraction_of_a_cell_it_crosses() -> (
    None
):
    steps, fraction = geometry(UNIFORM).split(LINKS)

    assert tuple(steps.shape) == (1, D2Q9.Q, 2, 2)
    assert steps.unique().tolist() == [1]
    torch.testing.assert_close(
        fraction, torch.full((1, D2Q9.Q, 2, 2), 0.5, dtype=torch.float64)
    )


def test_a_link_covers_the_scale_at_the_midpoint_of_its_path() -> None:
    """
    Over a ramp ``n = 1 + z / 10`` along the first axis, a population arriving at ``z``
    along ``+e`` departed ``n(z - n(z) / 2)`` back, along ``-e`` ``n(z + n(z) / 2)``, and
    along a link with no component on the axis its own ``n``: the midpoint rule of the
    characteristic, second order in the gradient. At ``z = 11`` the midpoints are 1.05
    cells off a node, so the scale is interpolated between two.
    """
    ramp = (1.0 + torch.arange(21, dtype=torch.float64) / 10.0).reshape(1, 1, 21, 1)
    z, n = 11, 2.1

    steps, fraction = geometry(ramp.expand(1, 1, 21, 3).contiguous()).split(LINKS)

    travelled = (steps + fraction)[0, :, z, 0]
    normal = LINKS[:, 0]
    expected = 1.0 + (z - normal * n / 2.0) / 10.0
    torch.testing.assert_close(travelled, expected.to(torch.float64))


@pytest.mark.parametrize(
    "rounding", [2.0000000000000004, 1.9999999999999998, 2.0000002]
)
def test_a_scale_within_the_tolerance_of_a_whole_number_is_that_number(
    rounding: float,
) -> None:
    """An authored ``2`` arrives as a ratio of speeds a ulp (or, in float32, a few
    hundred) from it, and must not become a fraction of a cell."""
    steps, fraction = geometry(
        torch.full((1, 1, 2, 2), rounding, dtype=torch.float64)
    ).split(LINKS)

    assert steps.unique().tolist() == [2]
    assert not bool(fraction.any())


def layered_geometry() -> MediumLinks:
    """Two regions along axis 0, the interface between cells 5 and 6, on a 10 x 2
    grid."""
    region = (torch.arange(10) >= 6).long().reshape(1, 1, 10, 1).expand(1, 1, 10, 2)
    return geometry(torch.ones(1, 1, 10, 2, dtype=torch.float64), region)


def test_a_link_reaches_the_cells_before_the_interface_it_crosses() -> None:
    """Pulled along ``+e``, cell ``6 + k`` reaches ``k`` steps back before the
    interface, a link along the interface or crossing none is unbounded, and a wrapped
    axis makes the seam an interface too (cell 0 is next to cell 9, in the other
    region)."""
    links = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1]])

    reach = layered_geometry().reach(links, frozenset())

    assert reach is not None
    assert reach.shape == (1, 4, 10, 2)
    assert reach[0, 1, 6:, 0].tolist() == [0, 1, 2, 3]
    assert reach[0, 2, :6, 0].tolist() == [5, 4, 3, 2, 1, 0]
    assert reach[0, 1, :6, 0].unique().tolist() == [UNBOUNDED_REACH]
    assert reach[0, 0].unique().tolist() == [UNBOUNDED_REACH]
    assert reach[0, 3].unique().tolist() == [UNBOUNDED_REACH]
    wrapped = layered_geometry().reach(links, None)
    assert wrapped is not None
    assert wrapped[0, 1, 0, 0].item() == 0  # cell 0 is next to cell 9 across the wrap


def test_a_medium_of_one_region_has_no_interface_and_no_reach() -> None:
    links = torch.tensor([[0, 0], [1, 0]])
    one_region = geometry(torch.ones(1, 1, 10, 2, dtype=torch.float64))

    assert layered_geometry().has_interfaces
    assert not one_region.has_interfaces
    assert one_region.reach(links, frozenset()) is None


def test_a_link_takes_its_midpoint_scale_from_its_own_region() -> None:
    """A ramp ``n = 1 + z / 10`` over cells 0 to 9 and a layer of ``n = 3`` from cell 10
    (a second region): the midpoint of a link from cell 9 that points into the layer is
    past the interface, and is held to the last cell of the ramp, whose scale it takes;
    a population is interpolated in its own medium, what crosses is the scatter's."""
    profile = torch.cat(
        [1.0 + torch.arange(10, dtype=torch.float64) / 10.0, torch.full((5,), 3.0)]
    )
    steps, fraction = geometry(
        profile.reshape(1, 1, 15, 1).expand(1, 1, 15, 2).contiguous(),
        (torch.arange(15) >= 10).long().reshape(1, 1, 15, 1).expand(1, 1, 15, 2),
    ).split(LINKS)

    travelled = (steps + fraction)[0, :, 9, 0]
    upstream = LINKS[:, 0] < 0
    torch.testing.assert_close(
        travelled[upstream], torch.full_like(travelled[upstream], 1.9)
    )


def cubic_profile(z: torch.Tensor) -> torch.Tensor:
    """A curved scale, ``n = 1.5 + (z - 10)^3 / 2000``, between about 1 and 2."""
    return 1.5 + (z - 10.0) ** 3 / 2000.0


def test_a_cubic_midpoint_takes_a_curved_scale_exactly_where_a_linear_one_does_not() -> (
    None
):
    """
    Over ``n(z)`` a cubic in ``z``, the cubic Lagrange sample of the scale at a link's
    midpoint ``z - n(z) e / 2`` is the profile itself there (four nodes determine a
    cubic); the linear one is off by the curvature over the cell.
    """
    z = torch.arange(21, dtype=torch.float64)
    scale = cubic_profile(z).reshape(1, 1, 21, 1).expand(1, 1, 21, 3).contiguous()
    cell = 15
    normal = LINKS[:, 0].to(torch.float64)
    expected = cubic_profile(cell - normal * cubic_profile(z[cell]) / 2.0)

    cubic = geometry(scale, midpoint_degree=3).split(LINKS)
    linear = geometry(scale).split(LINKS)

    torch.testing.assert_close((cubic[0] + cubic[1])[0, :, cell, 0], expected)
    off = ((linear[0] + linear[1])[0, :, cell, 0] - expected).abs()
    assert bool((off[normal != 0] > 1e-4).all())


def test_a_cubic_midpoint_reads_no_cell_of_another_region() -> None:
    """A curved ramp over cells 0 to 9 and a layer from cell 10 (a second region): the
    cubic sample near the interface leans on the ramp's own cells, one-sided, so
    whatever the layer holds, the ramp's links are the same, and still the cubic's own
    values."""
    z = torch.arange(15, dtype=torch.float64)
    region = (z >= 10).long().reshape(1, 1, 15, 1).expand(1, 1, 15, 2)

    def travelled(layer: float) -> torch.Tensor:
        profile = torch.where(z < 10, cubic_profile(z), torch.full_like(z, layer))
        steps, fraction = geometry(
            profile.reshape(1, 1, 15, 1).expand(1, 1, 15, 2).contiguous(),
            region,
            midpoint_degree=3,
        ).split(LINKS)
        return (steps + fraction)[0, :, :10, 0]

    slow, fast = travelled(1.2), travelled(3.0)

    torch.testing.assert_close(slow, fast)
    normal = LINKS[:, 0].to(torch.float64)
    cell = 8
    inside = normal < 0  # midpoints at 8.6-ish to 9: still in the ramp
    expected = cubic_profile(cell - normal * cubic_profile(z[cell]) / 2.0)
    torch.testing.assert_close(slow[inside, cell], expected[inside])


def test_a_region_too_short_for_a_cubic_samples_its_scale_linearly() -> None:
    """Three cells cannot hold a four-node stencil: their links take the linear sample."""
    profile = torch.tensor(
        [3.0, 3.0, 3.0, 1.0, 1.2, 1.4, 3.0, 3.0, 3.0, 3.0], dtype=torch.float64
    )
    labels = (torch.arange(10) >= 3).long() + (torch.arange(10) >= 6).long()
    region = labels.reshape(1, 1, 10, 1).expand(1, 1, 10, 2)
    scale = profile.reshape(1, 1, 10, 1).expand(1, 1, 10, 2).contiguous()

    cubic = geometry(scale, region, midpoint_degree=3).split(LINKS)
    linear = geometry(scale, region).split(LINKS)

    torch.testing.assert_close(
        (cubic[0] + cubic[1])[0, :, 3:6], (linear[0] + linear[1])[0, :, 3:6]
    )


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_a_link_covers_the_scale_at_the_midpoint_of_its_path_whatever_the_gradient(
    name: str,
) -> None:
    """
    Over a linear field ``n = 1.5 + g .

    x`` whose gradient points every which way, a
    population arriving at ``x`` along ``e`` departed ``n(x - n(x) e / 2) = n(x) - n(x)
    (g . e) / 2``, which linear interpolation along the link reproduces exactly: in any
    dimension and for a link at any angle to the gradient. Cells whose path leaves the
    grid are left out.
    """
    stream_lattice = lattice(name)
    links = stream_lattice.integer_links
    assert links is not None
    rank = links.shape[1]
    grid = (11,) * rank
    gradient = torch.tensor([0.03, -0.045, 0.02][:rank], dtype=torch.float64)
    axes = torch.meshgrid(
        *[torch.arange(extent, dtype=torch.float64) for extent in grid], indexing="ij"
    )
    scale = (
        1.5 + sum(g * axis for g, axis in zip(gradient, axes, strict=True))
    ).reshape(1, 1, *grid)

    steps, fraction = geometry(scale).split(links)

    inside = (slice(None), slice(None), *[slice(3, 8)] * rank)
    n = scale[inside]
    along = links.to(torch.float64) @ gradient
    expected = n - 0.5 * n * along.reshape(1, -1, *[1] * rank)
    torch.testing.assert_close((steps + fraction)[inside], expected)


def naive_reach(
    region: torch.Tensor, links: torch.Tensor, periodic: frozenset[int] | None
) -> torch.Tensor:
    """The farthest step back along each link that stays in the cell's region, one cell
    and one step at a time."""
    grid = tuple(region.shape[2:])
    reach = torch.full((1, links.shape[0], *grid), UNBOUNDED_REACH)
    for cell in itertools.product(*[range(extent) for extent in grid]):
        for q, link in enumerate(links.tolist()):
            for step in range(1, max(grid) + 1):
                other = []
                for axis, extent in enumerate(grid):
                    index = cell[axis] - link[axis] * step
                    wraps = periodic is None or axis in periodic
                    other.append(
                        index % extent if wraps else min(max(index, 0), extent - 1)
                    )
                if region[(0, 0, *other)] != region[(0, 0, *cell)]:
                    reach[(0, q, *cell)] = step - 1
                    break
    return reach


@pytest.mark.parametrize("periodic", [None, frozenset(), frozenset({1})])
def test_a_link_reaches_the_cells_before_any_change_of_region_in_three_dimensions(
    periodic: frozenset[int] | None,
) -> None:
    """The region is a field: a link steps from a cell to the first cell of another
    region along its own line, whichever way the regions lie, on open and wrapped axes."""
    generator = torch.Generator().manual_seed(0)
    region = torch.randint(0, 3, (1, 1, 5, 4, 6), generator=generator)
    links = lattice("D3Q27").integer_links
    assert links is not None
    medium = MediumLinks(
        scale=torch.ones(region.shape, dtype=torch.float64),
        region=region,
        midpoint_degree=1,
    )

    reach = medium.reach(links, periodic)

    assert reach is not None
    assert torch.equal(reach, naive_reach(region, links, periodic))
