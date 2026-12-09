# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The LBM Guo application of the multipole continuum sources.

The file discretizes the multipole sources [@Xiao2025] that the multipole machinery of
the physics put on the grid
(:func:`~neurde.physics_schemes.common.multipole.write_multipole_sources`: ``q`` and
``F_src`` on ``fields.forcing``). It holds the Guo term of the mass and the central
difference that the machinery asks for. The quadrupole force and the half steps of the
observables belong with that machinery and the physics.

``population_source`` and ``step`` import this file. It is separate from ``guo.py``,
whose kernel serves every force, because only the multipole law needs the mass term and
this difference.

The dipole and the quadrupole [@Xiao2025, Eqs. 13 and 14] are the same Guo kernel as a
force, so they are one momentum source ``F + G``. ``F_src`` carries the total, in the
population term
(:func:`~neurde.solver.lbm.forcing.guo.guo_population_projection`, the kernel every force
uses) and in the half-step velocity of [@Xiao2025, Eq. 18].

References:
- [@Xiao2025]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from torch import Tensor

from neurde.physics_schemes.common.multipole import (
    SpatialDerivative,
)
from neurde.utils.differences import finite_difference

if TYPE_CHECKING:
    from neurde.lattice import Lattice


def guo_monopole_projection(
    lattice: Lattice,
    observables: Mapping[str, Tensor],
    q: Tensor,
) -> Tensor:
    """
    Return the Guo population of a monopole mass injection ``q``.

    The formula is [@Xiao2025, Eq. 12]. The population has no ``1 - 1/(2 tau)``. It is in
    the peculiar frame, so its zeroth moment is ``q`` on a shifted lattice too.

    Args:
        lattice: The lattice of the solver.
        observables: The fields ``velocity`` and ``temperature``.
        q: The mass injection ``q``, one value per cell.

    Returns:
        The population of the mass injection, ``(B, Q, *spatial)``.
    """
    c, velocity = lattice.peculiar_frame(observables["velocity"])
    cs2 = lattice.reference_temperature
    cs4 = cs2 * cs2
    spatial_rank = velocity.ndim - 2

    w = lattice.weights(observables["temperature"])
    if len(w.shape) == 1:
        w = w.view(1, -1, *([1] * spatial_rank))

    D = c.shape[1]
    ones = [1] * spatial_rank
    cu = sum(c[:, d].view(1, -1, *ones) * velocity[:, d : d + 1] for d in range(D))
    u_sq = sum(velocity[:, d : d + 1] ** 2 for d in range(D))
    velocity_factor = 1.0 + cu / cs2 + (cu**2 - cs2 * u_sq) / (2.0 * cs4)
    return w * velocity_factor * q


def central_derivative(periodic_axes: frozenset[int]) -> SpatialDerivative:
    """
    Build the central difference along a spatial axis, in lattice units.

    See :func:`~neurde.utils.differences.finite_difference`. An axis in *periodic_axes*
    wraps. Any other axis takes one-sided differences at its two edges, so a field near an
    open boundary does not see the opposite one.

    Args:
        periodic_axes: The spatial axes that wrap.

    Returns:
        The function ``derivative(field, axis)``, which differences *field* along *axis*.
    """

    def derivative(field: Tensor, axis: int) -> Tensor:
        return finite_difference(field, axis, wrap=axis in periodic_axes)

    return derivative


__all__ = ["central_derivative", "guo_monopole_projection"]
