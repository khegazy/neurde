# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytic non-equilibrium part of the populations of a smooth viscous flow.

A case whose flow has a closed-form strain rate (a Taylor-Green vortex) or a strain rate
that its initializer can compute (a turbulent box) seeds the populations with this part.
The part is in a separate file, because the initializers of those cases are in other
groups and share it. The regularized collisions project the stress through the full
moment basis, so nothing else in ``neurde/`` holds this projection.
"""

from __future__ import annotations

import torch

from neurde.physics_schemes.common.isothermal import constant_temperature
from neurde.solver.base import KineticSolver


def non_equilibrium_from_strain(
    solver: KineticSolver, density: torch.Tensor, strain: torch.Tensor
) -> torch.Tensor:
    """
    Return the Skordos / Latt-Chopard non-equilibrium part of the populations.

    The first-order Chapman-Enskog expansion gives the non-equilibrium stress
    ``Pi^neq_ab = -2 rho nu S_ab``, with the strain rate
    ``S_ab = (d_a u_b + d_b u_a) / 2`` and the kinematic viscosity
    ``nu = cs^2 (tau - 1/2)``. The part of each population is::

        f^neq_i = -(w_i rho nu / cs^4) (e_ia e_ib - cs^2 delta_ab) S_ab

    The part carries no mass and no momentum. Its second moment is ``Pi^neq``. The
    populations ``F = Feq + f^neq`` start on the slow manifold of the kinetic equation,
    without the transient of an equilibrium start.

    The function reads ``nu`` from the physics. A ``tau - 1/2`` formed from ``tau``
    loses its digits when ``tau`` is near 1/2, which is the case at a high Reynolds
    number. The prefactor ``-tau / cs^2``, without the shift of 1/2, is too large by
    ``tau / (tau - 1/2)``.

    Args:
        solver: The LBM solver. It provides the lattice and the viscosity.
        density: The density in lattice units, shape ``(1, 1, *grid)``.
        strain: The strain rate in lattice units, shape ``(D, D, *grid)``. The tensor is
            symmetric.

    Returns:
        The part, shape ``(1, Q, *grid)``, in the dtype of *strain*.

    References:
        - [@Skordos1993]: the non-equilibrium correction of the populations.
        - [@Latt2006, Eq. 10]: the regularized non-equilibrium correction.
        - [@Krueger2017, Eq. 5.86]: the non-equilibrium population from the strain rate.
    """
    cs_squared = solver.lattice.reference_temperature
    viscosity = solver.physics.require_kinematic_viscosity_lattice().item()
    dim = strain.shape[0]
    links = solver.lattice.Q

    delta = torch.eye(dim, device=strain.device, dtype=strain.dtype)
    projector = solver.lattice.outer_product.to(strain) - cs_squared * delta
    axes = "xyzw"[:dim]
    projected = torch.einsum(f"qab,ab{axes}->q{axes}", projector, strain)

    weights = solver.lattice.weights(constant_temperature(solver.physics, density))
    weights = weights.view([links] + [1] * dim).to(strain)
    prefactor = -viscosity / (cs_squared * cs_squared)
    return (prefactor * weights * density[0] * projected).unsqueeze(0)
