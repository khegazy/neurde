# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Guo body-force kernel and half-force observable recovery
(neurde/solver/lbm/forcing/guo.py)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.solver.lbm.forcing import (
    guo_population_projection,
)
from tests.support import strategies as st_k
from tests.support.physics import lattice

GRID = (4, 4)
SHIFT_X = 0.344

CASES = [
    pytest.param(None, 0.1, id="unshifted"),
    pytest.param([SHIFT_X, 0.0], 0.2, id="shifted"),
]


@pytest.mark.property
@given(force=st_k.signed_tensor((1, 2, *GRID), bound=1.0e-2))
@settings(max_examples=20)
def test_guo_projection_first_moment_is_force(force: torch.Tensor) -> None:
    """The projection's momentum is the force itself (peculiar frame, so a shifted
    lattice is covered below); the collision delivers ``1 - 1/(2 tau)`` of it."""
    d2q9 = lattice("D2Q9")
    velocity = 0.05 * torch.ones_like(force)
    c = d2q9.velocities.to(torch.float64)

    source = guo_population_projection(lattice=d2q9, force=force, velocity=velocity)

    torch.testing.assert_close(
        torch.einsum("qd,bq...->bd...", c, source), force, rtol=1e-12, atol=1e-12
    )


@pytest.mark.property
@pytest.mark.parametrize(("shifts", "temperature"), CASES)
@given(force=st_k.signed_tensor((1, 2, *GRID), bound=1.0e-2))
@settings(max_examples=20)
def test_guo_force_term_conserves_mass_and_injects_the_leading_momentum(
    shifts: list[float] | None,
    temperature: float,
    force: torch.Tensor,
) -> None:
    """
    ``sum_i S_i = 0`` (the kernel injects no mass, shifted lattices included, because.

    it is written in the peculiar frame) and the peculiar momentum is ``F`` at the
    equilibrium velocity.
    """
    kernel_lattice = lattice(
        "D2Q9", shifts=shifts, use_static_weights=None if shifts is None else False
    )
    reference = kernel_lattice.reference_temperature
    temp = torch.full(
        (1, 1, *GRID), temperature if shifts else reference, dtype=torch.float64
    )
    density = torch.ones(1, 1, *GRID, dtype=torch.float64)
    velocity = torch.zeros(1, 2, *GRID, dtype=torch.float64)
    if shifts is not None:
        velocity[:, 0] = SHIFT_X
    u_eq = velocity + 0.5 * force / density

    source = guo_population_projection(
        lattice=kernel_lattice, force=force, velocity=u_eq, temperature=temp
    )

    mass = source.sum(dim=1)
    torch.testing.assert_close(mass, torch.zeros_like(mass), atol=1e-12, rtol=0.0)
    peculiar = kernel_lattice.velocities.to(torch.float64) - kernel_lattice.shifts
    momentum = torch.tensordot(source, peculiar, dims=([1], [0])).movedim(-1, 1)
    torch.testing.assert_close(momentum, force, rtol=1e-9, atol=1e-12)
