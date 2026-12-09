# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the discrete force on the ``f`` stencil with the Wu trapezoidal form.

The population source with ``f ≈ f^{eq}`` is

    S_i = (G · c_i) / (R T) f_i^{eq},

with the acceleration ``G = F / ρ`` and ``R T`` from the active compressible physics.
The file also holds the source coefficients of the collide and the bar-plus.

It sits in ``sources/`` beside ``energy.py``. The staging module, the collide and the
DUGKS bar-plus and face pass import it.

The collide and bar-plus coefficients follow [@Wu2016, Eqs. 17 and 24].

The equilibria of [@Kallikounis2022] (``f^{eq} = ρ W_i``) replace the
incompressible Maxwellian of that paper. The same trapezoidal force structure is applied
on the ``ft`` and ``gt`` stencils.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.units.relaxation import source_share
from neurde.utils.tensor import dtype_tiny

if TYPE_CHECKING:
    from neurde.lattice import Lattice


def momentum_acceleration(
    momentum_force: Tensor,
    density: Tensor,
) -> Tensor:
    """
    Compute the acceleration ``G = F / ρ``.

    Args:
        momentum_force: The momentum force density ``F``, ``(B, D, *spatial)``.
        density: The density ``ρ``, ``(B, 1, *spatial)``. The function clamps it to the
            smallest normal number of its dtype.

    Returns:
        The acceleration, same shape as *momentum_force*.
    """
    rho = density.clamp(min=dtype_tiny(density))
    return momentum_force / rho


def momentum_population_source(
    *,
    peculiar: Tensor,
    acceleration: Tensor,
    feq: Tensor,
    temperature: Tensor,
    r_specific: float,
) -> Tensor:
    """
    Compute the unprefactored force on ``f`` populations.

    The force is ``S_i = (xi_i - u) . G f_i^eq / R T``. The argument *peculiar* is
    ``xi_i - u``, the nodes relative to the fluid
    (:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.relative_velocities`).

    The nodes are the links and *peculiar* is ``c_i - u``. Without the ``u`` the source
    adds ``rho u . G / R T`` of mass. A box that a body force accelerates from rest gains
    that mass as ``a^2 t``.

    Args:
        peculiar: The nodes relative to the fluid, ``(B, Q, D, *spatial)``.
        acceleration: The acceleration ``G``, ``(B, D, *spatial)``.
        feq: The equilibrium populations, ``(B, Q, *spatial)``.
        temperature: The temperature ``T``, ``(B, 1, *spatial)``. The function clamps it
            to the smallest normal number of its dtype.
        r_specific: The specific gas constant ``R``.

    Returns:
        The source ``S_i``, ``(B, Q, *spatial)``.

    Raises:
        ValueError: If ``acceleration`` has fewer than two axes, or ``feq`` and
            ``acceleration`` differ in rank.
    """
    if acceleration.ndim < 2:
        raise ValueError(
            f"acceleration must be (B, D, *spatial), got {tuple(acceleration.shape)}"
        )
    if feq.ndim != acceleration.ndim:
        raise ValueError(
            f"feq rank {feq.ndim} must match acceleration rank {acceleration.ndim}"
        )
    rt = torch.as_tensor(
        r_specific, device=acceleration.device, dtype=acceleration.dtype
    ) * temperature.clamp(min=dtype_tiny(temperature))
    return feq * ((peculiar * acceleration.unsqueeze(1)).sum(dim=2) / rt)


def stress_population_source(
    *,
    lattice: Lattice,
    f: Tensor,
    feq: Tensor,
    acceleration: Tensor,
    temperature: Tensor,
    tau: Tensor,
    dt: float | Tensor,
) -> Tensor:
    """
    Compute the force on the non-equilibrium stress of ``f``.

    The force is third order in the peculiar frame.

    The source is ``S_i = W_i G_a A_bc H3_abc(c_i) / (2 s theta^3)``. It is the Hermite
    term of ``-G . grad_xi f_neq``, with ``f_neq = W (A : H2) / (2 theta^2)``.
    The symbols are:

    * ``A = sum_i f_neq,i c_i c_i``, the stress of the non-equilibrium populations in
      lattice units;
    * ``theta``, the lattice reference temperature;
    * ``s = sqrt(T / theta)``, the scale of the links;
    * ``H3_abc = c_a c_b c_c - theta (c_a delta_bc + c_b delta_ac + c_c delta_ab)``.

    The source adds no mass, momentum, energy or stress. It adds
    ``G_a Pi_bc + G_b Pi_ac + G_c Pi_ab`` to the third moment. The work of the force on
    the stress therefore shows up in the heat flux. The Wu kernel
    :func:`momentum_population_source` is the same force on ``feq`` alone.

    The populations *f* are the transformed populations. The physical ``f_neq`` is their
    distance from *feq* over ``1 + dt / 2 tau``. The own stress of the source is odd in the
    links and vanishes.

    Args:
        lattice: The lattice of the ``f`` populations.
        f: The transformed ``f`` populations, ``(B, Q, *spatial)``.
        feq: The equilibrium populations, ``(B, Q, *spatial)``.
        acceleration: The acceleration ``G``, ``(B, D, *spatial)``.
        temperature: The temperature ``T``, ``(B, 1, *spatial)``.
        tau: The viscous time of the cells.
        dt: The step.

    Returns:
        The source ``S_i``, ``(B, Q, *spatial)``.
    """
    theta = lattice.reference_temperature
    links = lattice.velocities.to(acceleration)  # (Q, D)
    spatial_ones = [1] * (acceleration.ndim - 2)
    c = links.view(1, links.shape[0], links.shape[1], *spatial_ones)
    weights = lattice.static_weights.to(acceleration)
    weights = weights.view(1, -1, *spatial_ones)

    f_neq = (f - feq) * source_share(tau, dt)
    stress = torch.einsum("bq...,bqa...,bqc...->bac...", f_neq, c, c)
    g_dot_c = (c * acceleration.unsqueeze(1)).sum(dim=2)
    stress_cc = torch.einsum("bac...,bqa...,bqc...->bq...", stress, c, c)
    trace = torch.einsum("baa...->b...", stress).unsqueeze(1)
    stress_g_c = torch.einsum("bac...,bc...,bqa...->bq...", stress, acceleration, c)
    h3 = g_dot_c * (stress_cc - theta * trace) - 2.0 * theta * stress_g_c
    scale = torch.sqrt(temperature / theta)
    return weights * h3 / (2.0 * scale * theta**3)


def collide_source_coeff(tau: Tensor, dt: float | Tensor) -> Tensor:
    """
    Compute the multiplier ``2 τ Δt / (2 τ + Δt)`` on ``S`` in the cell collide step.

    It is ``Δt`` times the :func:`~neurde.units.relaxation.source_share`.

    Args:
        tau: The viscous time ``τ``.
        dt: The step ``Δt``.

    Returns:
        The coefficient, of the shape of *tau*.
    """
    return dt * source_share(tau, dt)


def bar_source_coeff(tau: Tensor, dt: float | Tensor) -> Tensor:
    """
    Compute the multiplier ``3 τ h / (2 τ + Δt)`` on ``S`` in the bar-plus.

    Here ``h = Δt/2``. The value is three quarters of the collide's.

    Args:
        tau: The viscous time ``τ``.
        dt: The step ``Δt``.

    Returns:
        The coefficient, of the shape of *tau*.
    """
    return 0.75 * dt * source_share(tau, dt)


__all__ = [
    "bar_source_coeff",
    "collide_source_coeff",
    "momentum_acceleration",
    "momentum_population_source",
]
