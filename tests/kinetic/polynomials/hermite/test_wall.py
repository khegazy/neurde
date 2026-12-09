# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/kinetic/polynomials/hermite/wall.py`: the Grad ghost wall of the finite-volume
solver."""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.contracts import NodeFrame
from neurde.kinetic.polynomials.hermite.basis import (
    moment_exponents,
    moments_from_frame,
)
from neurde.kinetic.polynomials.hermite.wall import (
    contract_populations_toward_target,
    grad_wall_order,
    reconstruct_ghost_populations,
)
from neurde.utils.tensor import dtype_tiny
from tests.support.physics import lattice


def test_grad_wall_order_rejects_unsupported_lattice() -> None:
    with pytest.raises(ValueError, match="D2Q4"):
        grad_wall_order(lattice("D2Q4"))


@pytest.mark.parametrize("name", ["D1Q3", "D2Q9", "D3Q27"])
def test_grad_wall_order_of_a_supported_lattice(name: str) -> None:
    assert grad_wall_order(lattice(name)) == 2


def test_an_integer_product_of_five_nodes_carries_the_wall_contract() -> None:
    assert grad_wall_order(lattice("D2Q25", reference_temperature=1.0)) == 2


@pytest.mark.parametrize("name", ["D1Q2", "D2Q4"])
def test_grad_wall_order_refuses_an_unsupported_lattice(name: str) -> None:
    """A rule of two nodes has no cubic Hermite polynomial."""
    with pytest.raises(ValueError, match="not supported"):
        grad_wall_order(lattice(name))


def raw_moments(
    populations: torch.Tensor, d2q16, velocity: torch.Tensor, temperature: torch.Tensor
) -> dict[tuple[int, ...], torch.Tensor]:
    """The moments up to the second of ``(B, Q, N)`` populations held in a frame."""
    return moments_from_frame(
        populations,
        d2q16,
        NodeFrame(velocity=velocity, temperature=temperature),
        moment_exponents(2, 2),
        grad_abscissae=True,
    )


@pytest.mark.parametrize("ghost_temperature", [1.0, 1.3])
def test_a_ghost_cell_has_the_reflected_momentum_and_the_ghost_states_equilibrium_stress(
    ghost_temperature: float,
) -> None:
    """The cell past a no-slip wall: the density of the node, the momentum ``rho u_ghost`` of
    the reflection, and second moments ``rho (u_ghost u_ghost + T_ghost delta)`` plus the node's
    non-equilibrium stress (none here: the node is a Maxwellian), in the ghost's own frame."""
    d2q16 = lattice("D2Q16")
    n = 5
    generator = torch.Generator().manual_seed(0)
    rho = 0.8 + 0.4 * torch.rand(1, 1, n, generator=generator, dtype=torch.float64)
    u = 0.3 * torch.randn(1, 2, n, generator=generator, dtype=torch.float64)
    T = 0.9 + 0.2 * torch.rand(1, 1, n, generator=generator, dtype=torch.float64)
    node = rho * d2q16.static_weights.view(1, -1, 1).to(torch.float64)
    T_ghost = ghost_temperature * torch.ones_like(T)

    ghost = reconstruct_ghost_populations(
        node, lattice=d2q16, u_stencil=u, T_fluid=T, u_ghost=-u, T_ghost=T_ghost
    )
    moments = raw_moments(ghost, d2q16, -u, T_ghost)

    torch.testing.assert_close(moments[(0, 0)], rho[:, 0], rtol=1e-12, atol=1e-13)
    for axis, exponent in enumerate(((1, 0), (0, 1))):
        torch.testing.assert_close(
            moments[exponent], -rho[:, 0] * u[:, axis], rtol=1e-10, atol=1e-12
        )
    for exponent in ((2, 0), (0, 2)):
        axis = 0 if exponent == (2, 0) else 1
        expected = rho[:, 0] * (u[:, axis] ** 2 + T_ghost[:, 0])
        torch.testing.assert_close(moments[exponent], expected, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        moments[(1, 1)], rho[:, 0] * u[:, 0] * u[:, 1], rtol=1e-10, atol=1e-12
    )


def test_contract_populations_toward_target_restores_floor() -> None:
    """A negative channel is pulled back toward the positive target just far enough to
    sit at the floor."""
    floor = dtype_tiny(torch.float64)
    target = torch.tensor(
        [[[0.4], [0.3], [0.3]]], dtype=torch.float64
    )  # live (B, Q, N=1)
    populations = torch.tensor([[[0.9], [-0.2], [0.3]]], dtype=torch.float64)

    repaired, theta = contract_populations_toward_target(
        populations, target, floor=floor
    )

    assert float(theta) < 1.0
    assert torch.all(repaired >= floor - 1e-15)
