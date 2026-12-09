# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Poiseuille flow between two flat walls a fraction of a cell off the grid, on D2Q9 with
BGK and Guo forcing: the one flow whose exact profile tells how well a link wall places
the wall.
"""

from __future__ import annotations

import torch
from neurde.solver.lbm.boundaries.walls.bouzidi import (
    bouzidi_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.physics import lattice

F64 = torch.float64
CS2 = 1.0 / 3.0
NX = 4
SOLID_ROWS = 3
"""Rows of solid either side of the channel, enough for a stencil of degree 3."""


def poiseuille_error(
    *, degree: int | None, q: float, tau: float, fluid: int, force: float = 1e-5
) -> tuple[float, float]:
    """``(relative L2 error of the profile, signed relative error of the centreline
    velocity)`` of the steady flow in a channel of *fluid* rows whose two walls are
    ``q`` of a cell beyond the first and last, walled by interpolated bounce-back of
    *degree* (halfway bounce-back, whatever ``q``, for ``None``)."""
    units = lattice("D2Q9").integer_links
    e = units.to(F64)
    weights = torch.tensor(
        [(4 / 9, 1 / 9, 1 / 36)[int(abs(v).sum())] for v in units], dtype=F64
    )
    rows = fluid + 2 * SOLID_ROWS
    first, last = SOLID_ROWS, SOLID_ROWS + fluid - 1
    solid = torch.ones(NX, rows, dtype=torch.bool)
    solid[:, first : last + 1] = False
    links = extract_fluid_solid_links(solid, units)
    links.link_fraction = torch.full((links.n_links,), q, dtype=F64)
    nu = CS2 * (tau - 0.5)
    y = torch.arange(rows, dtype=F64)
    profile = force / (2 * nu) * (y - (first - q)) * ((last + q) - y)
    profile = torch.where(solid[0], torch.zeros_like(profile), profile)
    shape = (1, 1, NX, rows)
    gravity = torch.tensor([force, 0.0], dtype=F64).view(1, 2, 1, 1)

    def equilibrium(rho: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        cu = torch.einsum("qd,bdxy->bqxy", e, u)
        usq = (u * u).sum(1, keepdim=True)
        return (
            weights.view(1, -1, 1, 1)
            * rho
            * (1 + cu / CS2 + cu**2 / (2 * CS2**2) - usq / (2 * CS2))
        )

    def velocity(f: torch.Tensor) -> torch.Tensor:
        rho = f.sum(1, keepdim=True)
        return (torch.einsum("qd,bqxy->bdxy", e, f) + 0.5 * gravity) / rho

    ones = torch.ones(shape, dtype=F64)
    start = torch.zeros(1, 2, NX, rows, dtype=F64)
    start[:, 0] = profile
    f = equilibrium(ones, start)
    at_rest = equilibrium(ones, torch.zeros_like(start))
    previous = None
    for step in range(100_000):
        rho = f.sum(1, keepdim=True)
        u = velocity(f)
        spread = (e.view(1, 9, 2, 1, 1) - u.unsqueeze(1)) / CS2 + torch.einsum(
            "qd,bdxy->bqxy", e, u
        ).unsqueeze(2) * e.view(1, 9, 2, 1, 1) / CS2**2
        forcing = (
            (1 - 0.5 / tau)
            * weights.view(1, -1, 1, 1)
            * (spread * gravity.unsqueeze(1)).sum(2)
        )
        post = f - (f - equilibrium(rho, u)) / tau + forcing
        post = torch.where(solid.view(1, 1, NX, rows), at_rest, post)
        streamed = torch.stack(
            [
                torch.roll(post[:, i], shifts=(int(v[0]), int(v[1])), dims=(1, 2))
                for i, v in enumerate(units)
            ],
            dim=1,
        )
        f = (
            halfway_bounce_back_post_stream(streamed, links)
            if degree is None
            else bouzidi_link_post_stream(
                streamed, links, lattice_units=e, degree=degree
            )
        )
        if step % 200 == 0:
            ux = velocity(f)[0, 0, 0]
            if previous is not None and float(
                (ux - previous).abs().max()
            ) < 1e-13 * float(ux.abs().max()):
                break
            previous = ux
    ux = velocity(f)[0, 0, 0]
    channel = ~solid[0]
    middle = first + fluid // 2
    l2 = (ux[channel] - profile[channel]).pow(2).sum().sqrt()
    return (
        float(l2 / profile[channel].pow(2).sum().sqrt()),
        float((ux[middle] - profile[middle]) / profile[middle]),
    )
