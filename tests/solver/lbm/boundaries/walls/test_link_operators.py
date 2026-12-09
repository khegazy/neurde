# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The link-wise wall operators against one link at a time.

Each operator reads and writes the populations of every link of a set at once. Here each
link is followed on its own, at its coordinates, from the populations before any wall
touched them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Literal, NamedTuple

import pytest
import torch
from neurde.lattice.lattice import opposite_direction_indices
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    add_link_flux_increment,
    robin_m_scheme_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.bouzidi import (
    bouzidi_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.conditions.magnetic import (
    MagneticWall,
)
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
    thin_wall_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.physics import lattice

F64 = torch.float64
ALL = slice(None)
CASES = [("D2Q9", (14, 12)), ("D3Q27", (8, 7, 9))]


class Link(NamedTuple):
    position: int
    channel: int
    opposite: int
    fluid: tuple[int, ...]
    solid: tuple[int, ...]
    behind: tuple[int, ...]
    """The fluid node's neighbour one cell further from the wall (periodic)."""
    step: tuple[int, ...]


class Wall:
    """A random link set round a block with a solid slab on the grid's edge, and
    populations before the wall."""

    def __init__(self, name: str, shape: tuple[int, ...]) -> None:
        self.lat = lattice(name)
        self.units = self.lat.integer_links
        self.shape = shape
        self.generator = torch.Generator().manual_seed(7)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[tuple(slice(2, s - 3) for s in shape)] = True
        mask[..., :1] = True
        self.solid = mask
        self.links = extract_fluid_solid_links(mask, self.units)
        self.q = 0.05 + 0.95 * self.random(self.links.n_links)
        self.links.link_fraction = self.q
        self.f = self.random(2, self.units.shape[0], *shape)

    def random(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.generator, dtype=F64)

    def cell(self, flat: int) -> tuple[int, ...]:
        return tuple(
            int(c) for c in torch.unravel_index(torch.tensor(flat), self.shape)
        )

    def each(self) -> Iterator[Link]:
        for i in range(self.links.n_links):
            channel = int(self.links.direction[i])
            fluid = self.cell(int(self.links.fluid_flat[i]))
            step = [int(c) for c in self.units[channel]]
            yield Link(
                i,
                channel,
                int(self.links.opposite[i]),
                fluid,
                self.cell(int(self.links.solid_flat[i])),
                tuple(
                    (c - s) % n for c, s, n in zip(fluid, step, self.shape, strict=True)
                ),
                tuple(step),
            )

    def node(self, link: Link, k: int) -> tuple[int, ...]:
        """The cell ``x_f - k e`` behind the fluid node of *link* (periodic)."""
        return tuple(
            (c - k * s) % n
            for c, s, n in zip(link.fluid, link.step, self.shape, strict=True)
        )

    def is_solid(self, cell: tuple[int, ...]) -> bool:
        return bool(self.solid[cell])


@pytest.fixture(params=CASES, ids=lambda case: case[0])
def wall(request: pytest.FixtureRequest) -> Wall:
    name, shape = request.param
    return Wall(name, shape)


def test_halfway_bounce_back_returns_what_was_sent_into_the_solid(wall: Wall) -> None:
    want = wall.f.clone()
    for link in wall.each():
        want[ALL, link.opposite, *link.fluid] = wall.f[ALL, link.channel, *link.solid]

    got = halfway_bounce_back_post_stream(wall.f, wall.links)

    assert torch.equal(got, want)
    assert not torch.equal(got, wall.f)


def lagrange(nodes: list[int], k: int, at: float) -> float:
    """The basis polynomial of node *k* among *nodes*, at *at*."""
    weight = 1.0
    for m in nodes:
        if m != k:
            weight *= (at - m) / (k - m)
    return weight


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_bouzidi_interpolates_along_the_link_through_the_fluid_nodes_behind_it(
    wall: Wall, degree: int
) -> None:
    want = wall.f.clone()
    for link in wall.each():
        q = float(wall.q[link.position])
        foot = 1 - 2 * q
        at_wall = wall.f[ALL, link.channel, *link.solid]
        if q < 0.5:
            # the outgoing population at the wall's cell, then at the nodes behind
            nodes = [0] + [
                k for k in range(1, degree + 1) if not wall.is_solid(wall.node(link, k))
            ]
            value = lagrange(nodes, 0, foot) * at_wall
            for k in nodes[1:]:
                sent = wall.f[ALL, link.channel, *wall.node(link, k - 1)]
                value = value + lagrange(nodes, k, foot) * sent
        else:
            # solved for the unknown, given the population that reflected from x_f
            nodes = [0] + [
                k
                for k in range(1, degree + 1)
                if not wall.is_solid(wall.node(link, k - 1))
            ]
            value = at_wall
            for k in nodes[1:]:
                returned = wall.f[ALL, link.opposite, *wall.node(link, k)]
                value = value - lagrange(nodes, k, foot) * returned
            value = value / lagrange(nodes, 0, foot)
        want[ALL, link.opposite, *link.fluid] = value

    got = bouzidi_link_post_stream(
        wall.f, wall.links, lattice_units=wall.units, degree=degree
    )

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    assert bool((wall.q < 0.5).any()) and bool((wall.q >= 0.5).any())
    reach = wall.links.reach(wall.units, wall.shape, periodic=True, depth=degree)
    assert not bool(reach.valid_sent.all()), "some links have a solid node behind them"


def test_the_m_scheme_adds_the_flux_to_the_interpolated_population(wall: Wall) -> None:
    delta = wall.random(wall.links.n_links)
    want = wall.f.clone()
    for link in wall.each():
        q = float(wall.q[link.position])
        half = (
            (0.5 - q) * wall.f[ALL, link.channel, *link.fluid]
            + (0.5 + q) * wall.f[ALL, link.channel, *link.solid]
            + float(delta[link.position])
        )
        behind = wall.f[ALL, link.opposite, *link.behind]
        want[ALL, link.opposite, *link.fluid] = ((q - 0.5) * behind + half) / (q + 0.5)

    got = robin_m_scheme_link_post_stream(
        wall.f, wall.links, lattice_units=wall.units, delta_flux=delta
    )

    torch.testing.assert_close(got, want, rtol=1e-14, atol=1e-14)


def test_the_flux_increment_is_added_to_the_incoming_population(wall: Wall) -> None:
    delta = wall.random(wall.links.n_links)
    want = wall.f.clone()
    for link in wall.each():
        want[ALL, link.opposite, *link.fluid] += delta[link.position]

    got = add_link_flux_increment(wall.f, wall.links, delta)

    assert torch.equal(got, want)


def test_the_ladd_correction_removes_the_wall_momentum_from_each_incoming_link(
    wall: Wall,
) -> None:
    density = 1.0 + wall.random(2, *wall.shape)
    weights = wall.random(2, wall.units.shape[0])
    u_wall = wall.random(len(wall.shape))
    velocities = wall.units.to(F64)
    cs2 = float(wall.lat.reference_temperature)
    want = halfway_bounce_back_post_stream(wall.f, wall.links)
    for link in wall.each():
        c_dot_u = float((velocities[link.channel] * u_wall).sum())
        rho = density[ALL, *link.fluid]
        want[ALL, link.opposite, *link.fluid] -= (
            2 * weights[:, link.channel] * rho * c_dot_u / cs2
        )
    condition = StationaryNoSlip(
        links=wall.links,
        device=torch.device("cpu"),
        dtype=F64,
        lattice=wall.lat,
        apply_ladd_correction=True,
        wall_velocity=u_wall,
    )

    got = condition.apply(
        wall.f, density=density, lattice_velocities=velocities, weights=weights
    )

    torch.testing.assert_close(got, want, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("kind", ["conducting", "insulating"])
def test_a_magnetic_wall_bounces_each_component_back_or_reverses_it(
    wall: Wall, kind: Literal["conducting", "insulating"]
) -> None:
    weights = wall.random(wall.units.shape[0])
    field = torch.tensor([0.3, -0.2, 0.1], dtype=F64)
    g = wall.random(2, 3, *wall.f.shape[1:])
    want = g.clone()
    for link in wall.each():
        sent = g[ALL, ALL, link.channel, *link.solid]
        back = (
            sent if kind == "conducting" else 2 * weights[link.channel] * field - sent
        )
        want[ALL, ALL, link.opposite, *link.fluid] = back

    got = MagneticWall(
        links=wall.links, kind=kind, weights=weights, wall_field=field
    ).apply(g)

    torch.testing.assert_close(got, want, rtol=1e-14, atol=1e-14)


def test_a_thin_wall_bounces_back_what_crossed_it_from_either_side() -> None:
    units = lattice("D2Q9").integer_links
    opposite = opposite_direction_indices(units)
    shape = (10, 9)
    wall = thin_wall_links(
        axis=0,
        position=5,
        start=2,
        end=7,
        spatial_grid=shape,
        units=units,
        opposite=opposite,
        device=torch.device("cpu"),
    )
    f = torch.rand(2, 9, *shape, dtype=F64)
    want = f.clone()
    for q in range(9):
        bar = int(opposite[q])
        # What a positive channel holds in the layer above (it crossed from below)
        # is the population its opposite sends back into that layer.
        if int(units[q, 0]) > 0:
            want[:, bar, wall.mask_above] = f[:, q, wall.mask_above]
            want[:, q, wall.mask_below] = f[:, bar, wall.mask_below]

    got = wall.reflect(f)

    assert torch.equal(got, want)
    assert not torch.equal(got, f)


def test_an_open_grid_with_no_node_behind_a_link_refuses_to_interpolate() -> None:
    units = lattice("D2Q9").integer_links
    mask = torch.zeros(6, 6, dtype=torch.bool)
    mask[1:3, 2:4] = True
    links = extract_fluid_solid_links(mask, units, periodic=False)

    with pytest.raises(RuntimeError, match="left the .padded. brick"):
        links.reach(units, (6, 6), periodic=False, depth=1)


def test_what_a_wall_derives_from_its_links_is_found_once(wall: Wall) -> None:
    shape = wall.shape
    cells = math.prod(shape)
    at = wall.links.offsets(shape)
    reach = wall.links.reach(wall.units, shape, periodic=True, depth=3)

    assert wall.links.offsets(shape) is at
    assert wall.links.reach(wall.units, shape, periodic=True, depth=3) is reach
    for link in wall.each():
        i = link.position
        assert int(at.solid[i]) == link.channel * cells + flat(link.solid, shape)
        assert int(at.fluid[i]) == link.channel * cells + flat(link.fluid, shape)
        assert int(at.incoming[i]) == link.opposite * cells + flat(link.fluid, shape)
        for k in (1, 2, 3):
            assert int(reach.sent[i, k - 1]) == link.channel * cells + flat(
                wall.node(link, k - 1), shape
            )
            assert int(reach.returned[i, k - 1]) == link.opposite * cells + flat(
                wall.node(link, k), shape
            )
        for k in range(4):
            assert bool(reach.valid_sent[i, k]) == (
                not wall.is_solid(wall.node(link, k))
            )
            assert bool(reach.valid_returned[i, k]) == (
                k == 0 or not wall.is_solid(wall.node(link, k - 1))
            )
    assert not bool(reach.valid_sent.all())


def flat(cell: tuple[int, ...], shape: tuple[int, ...]) -> int:
    position = 0
    for c, n in zip(cell, shape, strict=True):
        position = position * n + c
    return position


@pytest.mark.parametrize(
    ("name", "shape"), [("D2Q9", (20, 20)), ("D3Q27", (14, 14, 14))]
)
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_a_wall_of_degree_p_recovers_the_arrival_of_a_polynomial_field_of_degree_p(
    name: str, shape: tuple[int, ...], degree: int
) -> None:
    """
    A population that leaves the point ``1 - q`` from the wall arrives back at the
    fluid node at ``q``. Along the link let the population moving towards the wall be a
    polynomial ``H`` of the distance from the wall and the one moving away a polynomial
    ``G``, both of degree p: the arrival is ``H(1 - q)`` for a wall nearer than halfway
    and ``G(q)`` for one further, whatever q. (Where the population that reflected from
    the fluid node is ``G(1 - q)``.) The wall has to find it from the nodes of those
    fields alone.
    """
    lat = lattice(name)
    units = lat.integer_links
    generator = torch.Generator().manual_seed(11)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[tuple(slice(s // 2 - 2, s // 2 + 2) for s in shape)] = True
    links = extract_fluid_solid_links(mask, units)
    n = links.n_links
    q = 0.05 + 0.95 * torch.rand(n, generator=generator, dtype=F64)
    links.link_fraction = q
    reach = links.reach(units, shape, periodic=True, depth=degree)
    assert bool(reach.valid_sent.all()) and bool(reach.valid_returned.all())
    cells = math.prod(shape)
    h = torch.rand(n, degree + 1, generator=generator, dtype=F64) - 0.5
    g = torch.rand(n, degree + 1, generator=generator, dtype=F64) - 0.5

    def poly(coefficients: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return (coefficients * s.unsqueeze(1) ** torch.arange(degree + 1)).sum(dim=1)

    f = torch.rand(1, units.shape[0], cells, generator=generator, dtype=F64)
    near = q < 0.5
    at = links.offsets(shape)
    f[0].view(-1)[at.solid] = torch.where(near, poly(h, q), poly(g, 1 - q))
    for k in range(1, degree + 1):
        f[0].view(-1)[reach.sent[:, k - 1]] = poly(h, q + k)
        f[0].view(-1)[reach.returned[:, k - 1]] = poly(g, q + k)
    f = f.view(1, units.shape[0], *shape)
    want = torch.where(near, poly(h, 1 - q), poly(g, q))

    got = bouzidi_link_post_stream(f, links, lattice_units=units, degree=degree)

    arrived = got.reshape(1, -1)[0, at.incoming]
    torch.testing.assert_close(arrived, want, rtol=1e-9, atol=1e-10)
    assert bool(near.any()) and bool((~near).any())


@pytest.mark.parametrize("degree", [1, 2])
def test_a_wall_of_degree_p_is_not_exact_for_a_polynomial_of_degree_p_plus_one(
    degree: int,
) -> None:
    units = lattice("D2Q9").integer_links
    shape = (20, 20)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[8:12, 8:12] = True
    links = extract_fluid_solid_links(mask, units)
    q = torch.full((links.n_links,), 0.3, dtype=F64)
    links.link_fraction = q
    reach = links.reach(units, shape, periodic=True, depth=degree)
    at = links.offsets(shape)
    power = degree + 1
    f = torch.zeros(1, units.shape[0], 400, dtype=F64)
    f[0].view(-1)[at.solid] = q**power
    for k in range(1, degree + 1):
        f[0].view(-1)[reach.sent[:, k - 1]] = (q + k) ** power

    got = bouzidi_link_post_stream(
        f.view(1, -1, *shape), links, lattice_units=units, degree=degree
    )

    error = got.reshape(1, -1)[0, at.incoming] - (1 - q) ** power
    assert float(error.abs().min()) > 1e-3
