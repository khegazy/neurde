# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Guo discrete body-force term of the lattice Boltzmann step.

The file holds ``guo_population_projection``, the discrete Guo kernel for every source the
LBM delivers or writes (:mod:`neurde.solver.lbm.forcing.population_source`). Immersed
boundaries, porous media and the tests share it.

The kernel depends on the lattice and the observables alone. ``population_source`` imports it,
so it sits apart from the code that decides which sources a step carries.

The method is the classic Guo forcing [@Guo2002a]. The equilibrium uses a velocity shifted by
half the force. The discrete population source has the prefactor ``(1 - 1/(2 τ))``. The
kernel is evaluated in the lattice peculiar frame (``c - S``, ``u - S``), so globally
shifted lattices still satisfy ``Σ_i S_i = 0``. The lab-frame form ``c = e + S`` with
``Σ w c = S`` injects spurious mass under body forces (IBM, gravity and others).

References:
    - [@Guo2002a]: the discrete forcing term.
    - [@Xiao2025]: the dipole and quadrupole forms in
      :mod:`neurde.solver.lbm.forcing.multipole`, algebraically the same force kernel
      for a continuum force density.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from neurde.lattice import Lattice


def guo_population_projection(
    *,
    lattice: Lattice,
    force: Tensor,
    velocity: Tensor,
    temperature: Tensor | None = None,
) -> Tensor:
    """
    Return the unprefactored Guo population source, without ``1 - 1/(2τ)``.

    Args:
        lattice: The lattice of the solver.
        force: The body force density, ``(B, D, *spatial)``.
        velocity: The velocity, same shape as *force*.
        temperature: The temperature, which sets the squared sound speed. None means the
            lattice's reference temperature.

    Returns:
        The population source, ``(B, Q, *spatial)``.

    Raises:
        ValueError: If *force* has fewer than two axes, if *velocity* and *force* differ
            in shape, or if the dimension of *force* is not the lattice's.

    Reference:
        [@Guo2002a]
    """
    if force.ndim < 2:
        raise ValueError(
            f"body_force must be (B, D, *spatial), got shape {tuple(force.shape)}"
        )
    if velocity.shape != force.shape:
        raise ValueError(
            f"velocity shape {tuple(velocity.shape)} != force {tuple(force.shape)}"
        )

    spatial_rank = force.ndim - 2
    spatial_ones = [1] * spatial_rank
    batch = force.shape[0]

    c, u_kernel = lattice.peculiar_frame(velocity)
    q, dim = c.shape
    if force.shape[1] != dim:
        raise ValueError(f"body_force dim {force.shape[1]} != lattice dim {dim}")

    if temperature is not None:
        cs2 = temperature.to(dtype=force.dtype, device=force.device)
    else:
        cs2 = force.new_tensor(lattice.reference_temperature)
    cs4 = cs2 * cs2

    if temperature is not None:
        w = lattice.weights(temperature)
    else:
        w = lattice.static_weights.to(dtype=force.dtype, device=force.device)
    if w.ndim == 1:
        w = w.view(1, q, *spatial_ones)
    elif w.ndim == 2:
        w = w.view(batch, q, *spatial_ones)

    c_view = c.view(1, q, dim, *spatial_ones)
    cF = (c_view * force.unsqueeze(1)).sum(dim=2)
    cu = (c_view * u_kernel.unsqueeze(1)).sum(dim=2)
    uF = (u_kernel * force).sum(dim=1, keepdim=True)

    stress = (cu * cF - cs2 * uF) / cs4
    force_factor = cF / cs2 + stress
    return w * force_factor
