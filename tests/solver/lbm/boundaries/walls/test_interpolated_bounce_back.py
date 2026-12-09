# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Interpolated bounce-back on links cut at a fraction of the way to the wall: Bouzidi's
(`...walls.bouzidi`) and the Robin M-scheme's (`...mesoscopic_reconstruction`), each
checked against the formula applied link by link."""

from __future__ import annotations

from collections.abc import Callable

import torch
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    robin_m_scheme_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.bouzidi import (
    bouzidi_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.links import (
    BoundaryLinkSet,
    extract_fluid_solid_links,
)
from tests.support.physics import lattice

GRID = (10, 10)
DT = torch.float64
FLUX = 0.07

type Tensor = torch.Tensor
type LinkFormula = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]
"""``(f_q at the solid, f_q at the fluid, f_bar one cell back, the link's q)`` to the
incoming population."""


def _cut_links() -> tuple[BoundaryLinkSet, Tensor, Tensor]:
    """The links around a block, half of them cut before the midpoint and half after,
    with the lattice's links and a random population."""
    units = lattice("D2Q9").integer_links
    solid = torch.zeros(GRID, dtype=torch.bool)
    solid[3:7, 3:7] = True
    links = extract_fluid_solid_links(solid, units)
    links.link_fraction = torch.where(
        torch.arange(links.n_links) % 2 == 0,
        torch.tensor(0.3, dtype=DT),
        torch.tensor(0.8, dtype=DT),
    )
    generator = torch.Generator().manual_seed(2)
    f = 0.1 + torch.rand(1, 9, *GRID, generator=generator, dtype=DT)
    return links, units, f


def _per_link(
    f: Tensor, links: BoundaryLinkSet, units: Tensor, new_value: LinkFormula
) -> Tensor:
    """*f* with, on each link, the incoming population ``new_value`` -- the formulas as
    they are written."""
    out = f.clone()
    flat = f.reshape(1, 9, -1)
    result = out.reshape(1, 9, -1)
    for k in range(links.n_links):
        q, bar = int(links.direction[k]), int(links.opposite[k])
        fluid, solid = int(links.fluid_flat[k]), int(links.solid_flat[k])
        cell = torch.unravel_index(torch.tensor(fluid), GRID)
        prev = [(int(c) - int(e)) % n for c, e, n in zip(cell, units[q], GRID)]
        prev_flat = prev[0] * GRID[1] + prev[1]
        result[0, bar, fluid] = new_value(
            flat[0, q, solid],
            flat[0, q, fluid],
            flat[0, bar, prev_flat],
            links.require_link_fraction()[k],
        )
    return out


def test_bouzidi_bounce_back_interpolates_on_both_sides_of_the_midpoint() -> None:
    links, units, f = _cut_links()

    def new_value(f_s: Tensor, f_f: Tensor, f_bar_prev: Tensor, q: Tensor) -> Tensor:
        if q < 0.5:
            return 2 * q * f_s + (1 - 2 * q) * f_f
        return f_s / (2 * q) + (1 - 1 / (2 * q)) * f_bar_prev

    expected = _per_link(f, links, units, new_value)

    out = bouzidi_link_post_stream(f, links, lattice_units=units)

    torch.testing.assert_close(out, expected, rtol=1e-13, atol=1e-14)


def test_the_robin_m_scheme_adds_its_flux_to_the_interpolated_bounce_back() -> None:
    links, units, f = _cut_links()

    def new_value(f_s: Tensor, f_f: Tensor, f_bar_prev: Tensor, q: Tensor) -> Tensor:
        h_m = (0.5 - q) * f_f + (0.5 + q) * f_s + FLUX
        return ((q - 0.5) * f_bar_prev + h_m) / (q + 0.5)

    expected = _per_link(f, links, units, new_value)

    out = robin_m_scheme_link_post_stream(
        f, links, lattice_units=units, delta_flux=FLUX
    )

    torch.testing.assert_close(out, expected, rtol=1e-13, atol=1e-14)
