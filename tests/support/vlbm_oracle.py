# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A plain-torch oracle of the vectorial LBM [@Bukreev2026] for 2-D ideal compressible MHD:
D2Q9, periodic, shifts zero, in lattice units.

It shares nothing with the physics under test: the populations are one tensor
``(component, node, x, y)``, the equilibria are one loop over the six components of
``Q = (rho, rho u, rho v, E, Bx, By)``, the stream is ``torch.roll``.
"""

from __future__ import annotations

import torch

LINKS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
WEIGHTS = (4 / 9, *[1 / 9] * 4, *[1 / 36] * 4)
CS2 = 1.0 / 3.0


def conserved(
    density: torch.Tensor,
    velocity: torch.Tensor,
    field: torch.Tensor,
    pressure: torch.Tensor,
    gamma: float,
) -> list[torch.Tensor]:
    """``(rho, rho u, rho v, E, Bx, By)`` of ``(x, y)`` fields; velocity and field are
    ``(2, x, y)``."""
    energy = (
        pressure / (gamma - 1.0)
        + 0.5 * density * (velocity**2).sum(dim=0)
        + 0.5 * (field**2).sum(dim=0)
    )
    return [density, *(density * velocity), energy, *field]


def fluxes(q: list[torch.Tensor], gamma: float) -> list[list[torch.Tensor]]:
    """``Phi[k][a]``: the flux of component ``k`` along ``a``."""
    rho, mx, my, energy, bx, by = q
    ux, uy = mx / rho, my / rho
    u, b, m = (ux, uy), (bx, by), (mx, my)
    magnetic = 0.5 * (bx * bx + by * by)
    pressure = (gamma - 1.0) * (energy - 0.5 * rho * (ux * ux + uy * uy) - magnetic)
    total = pressure + magnetic
    induction = ux * bx + uy * by
    out = [[mx, my]]
    for k in range(2):
        out.append(
            [m[k] * u[a] + (total if a == k else 0.0) - b[a] * b[k] for a in range(2)]
        )
    out.append([(energy + total) * u[a] - b[a] * induction for a in range(2)])
    for k in range(2):
        out.append([u[a] * b[k] - b[a] * u[k] for a in range(2)])
    return out


def equilibrium(q: list[torch.Tensor], gamma: float) -> torch.Tensor:
    """
    ``w_i (Q_k + c_i .

    Phi_k / cs^2)``, ``(6, 9, x, y)``.
    """
    links = torch.tensor(LINKS, dtype=q[0].dtype)
    weights = torch.tensor(WEIGHTS, dtype=q[0].dtype).view(-1, 1, 1)
    phi = fluxes(q, gamma)
    return torch.stack(
        [
            weights
            * (
                q[k]
                + (
                    links[:, 0].view(-1, 1, 1) * phi[k][0]
                    + links[:, 1].view(-1, 1, 1) * phi[k][1]
                )
                / CS2
            )
            for k in range(6)
        ]
    )


def divergence(field: torch.Tensor) -> torch.Tensor:
    """The central difference ``d_x Bx + d_y By`` of a ``(2, x, y)`` field, in cells."""
    return 0.5 * (field[0].roll(-1, 0) - field[0].roll(1, 0)) + 0.5 * (
        field[1].roll(-1, 1) - field[1].roll(1, 1)
    )


def lattice_divergence(field: torch.Tensor) -> torch.Tensor:
    """
    ``(1 / cs^2) sum_i w_i c_i .

    B(x + c_i)`` of a ``(2, x, y)`` field, in cells: the
    divergence of the first moment of the magnetic populations, which the lattice keeps
    (``i sin k_x (2 + cos k_y) / 3`` along ``x``), written out link by link.
    """
    total = torch.zeros_like(field[0])
    for (cx, cy), weight in zip(LINKS, WEIGHTS, strict=True):
        shifted = field.roll((-cx, -cy), (1, 2))
        total = total + weight * (cx * shifted[0] + cy * shifted[1])
    return total / CS2


def powell_source(q: list[torch.Tensor], div: torch.Tensor) -> list[torch.Tensor]:
    """
    ``-div B (0, B, u .

    B, u)`` of the state *q* with the divergence *div*, ordered as
    ``(rho, rho u, rho v, E, Bx, By)``.
    """
    rho, mx, my, _, bx, by = q
    ux, uy = mx / rho, my / rho
    return [
        torch.zeros_like(div),
        -div * bx,
        -div * by,
        -div * (ux * bx + uy * by),
        -div * ux,
        -div * uy,
    ]


def reported(q: list[torch.Tensor]) -> list[torch.Tensor]:
    """The state a step reports from the one its populations hold: advanced by the half
    step of the Powell source at the state it reports, ``p* = p + S_p(B*) / 2`` and
    ``B* = B + S_B(p*) / 2`` by fixed-point iteration (the divergence is the held
    populations'), then ``E* = E + S_E(p*, B*) / 2``."""
    rho, mx, my, energy, bx, by = q
    div = lattice_divergence(torch.stack([bx, by]))
    mx_star, my_star, bx_star, by_star = mx, my, bx, by
    for _ in range(200):
        mx_star = mx - 0.5 * div * bx_star
        my_star = my - 0.5 * div * by_star
        bx_star = bx - 0.5 * div * mx_star / rho
        by_star = by - 0.5 * div * my_star / rho
    star = [rho, mx_star, my_star, energy, bx_star, by_star]
    return [*star[:3], energy + 0.5 * powell_source(star, div)[3], *star[4:]]


def seed(q: list[torch.Tensor], gamma: float) -> torch.Tensor:
    """The populations of a start from the state *q*: its equilibrium less half the
    Powell source, the divergence being that of the field the populations then hold
    (which the source's own half has moved: found by iteration)."""
    weights = torch.tensor(WEIGHTS, dtype=q[0].dtype).view(-1, 1, 1)
    equilibria = equilibrium(q, gamma)
    held = list(equilibria.sum(dim=1))
    for _ in range(200):
        div = lattice_divergence(torch.stack(held[4:]))
        source = torch.stack(powell_source(q, div)).unsqueeze(1)
        f = equilibria - 0.5 * weights * source
        held = list(f.sum(dim=1))
    return f


def step(
    f: torch.Tensor, gamma: float, excess: float, excess_magnetic: float
) -> torch.Tensor:
    """
    One collide (the two magnetic populations at ``tau = 1/2 + excess_magnetic``, the.

    others at ``1/2 + excess``) towards the equilibrium of the state the populations
    report, with the share ``1 - 1 / (2 tau)`` of the Powell source (the divergence the
    lattice keeps, :func:`lattice_divergence`, of the field they hold), and the stream of
    the populations ``f``, ``(6, 9, x, y)``.
    """
    held = list(f.sum(dim=1))
    star = reported(held)
    div = lattice_divergence(torch.stack(held[4:]))
    rate = torch.tensor(
        [1.0 / (0.5 + excess)] * 4 + [1.0 / (0.5 + excess_magnetic)] * 2,
        dtype=f.dtype,
    ).view(6, 1, 1, 1)
    source = torch.stack(powell_source(star, div))
    weights = torch.tensor(WEIGHTS, dtype=f.dtype).view(-1, 1, 1)
    f = f - rate * (f - equilibrium(star, gamma))
    f = f + (1.0 - 0.5 * rate) * weights * source.unsqueeze(1)
    streamed = f.clone()
    for i, (cx, cy) in enumerate(LINKS):
        streamed[:, i] = f[:, i].roll((cx, cy), (1, 2))
    return streamed


def run(
    density: torch.Tensor,
    velocity: torch.Tensor,
    field: torch.Tensor,
    pressure: torch.Tensor,
    *,
    gamma: float,
    excess: float,
    excess_magnetic: float,
    steps: int,
) -> list[torch.Tensor]:
    """``(rho, rho u, rho v, E, Bx, By)`` a step reports after *steps* steps from the
    state."""
    f = seed(conserved(density, velocity, field, pressure, gamma), gamma)
    for _ in range(steps):
        f = step(f, gamma, excess, excess_magnetic)
    return reported(list(f.sum(dim=1)))
