# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The discrete H-theorem of a forced entropic step.

A step is ``f'' = g0 + r``: ``g0 = f + omega (Feq0 - f)`` the collision toward the equilibrium of
the populations' own moments (``omega = alpha / 2 tau``), ``r`` what the source delivered. So

    H(f'') - H(f) = -D + J,   D = H(f) - H(g0),   J = H(f'') - H(g0).

ELBM's guarantee is on ``D``: with ``alpha`` the isoentropy root of ``f -> Feq0`` and
``tau >= 1/2``, the mirror point ``f + alpha (Feq0 - f)`` has the entropy of ``f`` and ``H`` is
convex, so every point of the segment up to ``omega <= alpha`` has less. ``J`` is the source's
doing and carries no sign: to first order it is the thermodynamic work of the delivered
moments, ``(1 + a) sum r + b . sum r c`` with ``ln(feq0/w) = a + b . c`` (the entropic
equilibrium is linear in ``c`` there), and to second order ``sum r^2 / 2 g0``.

With the stabilizer given the source-shifted ``Feq`` instead, ``alpha`` is a root of a different
segment, and the collision toward the equilibrium of ``f`` can *create* entropy.
"""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.entropy import entropy_h
from tests.support.multipole import ForcedStep, forced_step

# Rounding in H, a sum of nine terms of order 0.1.
ROUNDOFF = 1e-13


def entropy(step: ForcedStep, populations: torch.Tensor) -> torch.Tensor:
    return entropy_h(populations, step.weights.to(populations))


def dissipation(step: ForcedStep) -> torch.Tensor:
    """``D = H(f) - H(g0)``, per cell."""
    return entropy(step, step.before) - entropy(step, step.unforced)


CASES = [
    pytest.param(1e-4, 1e-2, id="a-source-100x-the-nonequilibrium"),
    pytest.param(1e-2, 1e-3, id="a-weak-source"),
    pytest.param(3e-1, 1e-3, id="far-from-equilibrium"),
]


@pytest.mark.parametrize(("nonequilibrium", "source"), CASES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_collision_of_a_forced_step_dissipates(
    nonequilibrium: float, source: float, seed: int
) -> None:
    step = forced_step(
        state_equilibrium=True, nonequilibrium=nonequilibrium, source=source, seed=seed
    )

    assert float(dissipation(step).min()) > -ROUNDOFF


def test_with_the_shifted_equilibrium_in_the_balance_the_collision_creates_entropy() -> (
    None
):
    """The failure mode this replaced: a source 100x the nonequilibrium moves ``alpha`` off the
    root of the segment the collision relaxes along."""
    step = forced_step(
        state_equilibrium=False, nonequilibrium=1e-4, source=1e-2, seed=0
    )

    assert float(dissipation(step).min()) < -1e-8


@pytest.mark.parametrize(("nonequilibrium", "source"), CASES[:2])
def test_the_entropy_a_source_injects_is_its_work_and_its_kinetic_term(
    nonequilibrium: float, source: float
) -> None:
    step = forced_step(
        state_equilibrium=True, nonequilibrium=nonequilibrium, source=source, seed=3
    )
    lattice = step.lattice
    f, g0, r = step.before, step.unforced, step.delivered
    c = lattice.velocities.to(f)
    injected = entropy(step, step.after) - entropy(step, g0)
    rho = f.sum(dim=1)
    u = torch.einsum("bq...,qd->bd...", f, c) / rho.unsqueeze(1)
    root = torch.sqrt(1.0 + 3.0 * u**2)
    a = torch.log(rho) + torch.log(2.0 - root).sum(dim=1)
    b = torch.log((2.0 * u + root) / (1.0 - u))
    mass = r.sum(dim=1)
    momentum = torch.einsum("bq...,qd->bd...", r, c)
    first_order = (a + 1.0) * mass + (b * momentum).sum(dim=1)
    kinetic = 0.5 * (r * r / g0).sum(dim=1)

    scale = injected.abs().sum()
    assert scale > 1e-6
    assert (injected - first_order - kinetic).abs().sum() < 1e-2 * scale
