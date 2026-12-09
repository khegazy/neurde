# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Lagrangian energy terms W and Q of the continuum IBM.

``force_work_lagrangian`` and ``heat_source_lagrangian`` compute the force work W and
the isothermal heat source Q at the markers. Both are pure tensor formulas.

``ibm.manager`` calls them for each obstacle, and ``tests/ibm/test_energy.py`` tests
them alone. They are a separate file because they need neither the manager nor a solver,
and ``manager.py`` is already long.
"""

from __future__ import annotations

from torch import Tensor

from neurde.utils.tensor import dtype_tiny


def force_work_lagrangian(
    u_desired: Tensor,
    u_interpolated: Tensor,
    force_lagrangian: Tensor,
) -> Tensor:
    """
    Return the force work ``W = ((u_B + u*)/2) · Λ`` at the markers.

    Args:
        u_desired: The desired marker velocity ``u_B``, shape ``(B, D, N)``.
        u_interpolated: The fluid velocity ``u*`` interpolated to the markers, shape
            ``(B, D, N)``.
        force_lagrangian: The force density ``Λ`` on the markers, shape ``(B, D, N)``.

    Returns:
        The work of the force, summed over the ``D`` components, shape ``(B, 1, N)``.
    """
    return 0.5 * ((u_desired + u_interpolated) * force_lagrangian).sum(
        dim=1, keepdim=True
    )


def heat_source_lagrangian(
    T_desired: Tensor,
    T_interpolated: Tensor,
    density_interpolated: Tensor,
    *,
    Cv: float,
    dt: float = 1.0,
    stiffness: float = 1.0,
) -> Tensor:
    """
    Return the isothermal heat source ``Q = κ ρ Cv (T_B - T*)/Δt`` at the markers.

    Args:
        T_desired: The desired marker temperature ``T_B``, shape ``(B, 1, N)``.
        T_interpolated: The fluid temperature ``T*`` interpolated to the markers, shape
            ``(B, 1, N)``.
        density_interpolated: The fluid density ``ρ`` interpolated to the markers, shape
            ``(B, 1, N)``. A floor of ``dtype_tiny`` bounds it from below.
        Cv: The specific heat at constant volume.
        dt: The time step ``Δt``. The default is 1.
        stiffness: The gain ``κ``. The default is 1.

    Returns:
        The heat source, shape ``(B, 1, N)``.
    """
    rho = density_interpolated.clamp_min(dtype_tiny(density_interpolated))
    return stiffness * rho * Cv * (T_desired - T_interpolated) / dt


__all__ = ["force_work_lagrangian", "heat_source_lagrangian"]
