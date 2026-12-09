# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Predict the velocity, average optional sources and store the trapezoid corrector state.

The helpers serve the time centering of the finite-volume grid sources. The staging module imports
them. They are a separate file because they need only tensors, the solver's scratch and
its backup type, and a test drives them alone.

The volume update of [@Wu2016] uses ``(Δt/2)(S^n + S^{n+1})``. The collide and bar
coefficients already match the single-``S`` rearrangement when ``S^{n+1} ≈ S^n``. The
centering policies choose how ``S`` and the continuum ``F`` are sampled before the
collide. See :mod:`neurde.solver.finite_volume.forcing.policy`.

References:
    - [@Wu2016]: the DUGKS volume update with a force term.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from neurde.fields import Fields
from neurde.solver.finite_volume.timestepping.backup import TrialBackup
from neurde.utils.tensor import dtype_tiny

if TYPE_CHECKING:
    from neurde.solver.finite_volume.forcing.staging import PopulationSourcePack
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


def euler_predict_velocity(
    velocity: Tensor,
    momentum_force: Tensor,
    density: Tensor,
    *,
    dt: float,
) -> Tensor:
    """
    Predict the velocity ``u^{n+1} ≈ u^n + Δt F^n/ρ`` for the trapezoid centering.

    Args:
        velocity: The velocity ``u^n``, ``(B, D, *spatial)``.
        momentum_force: The momentum force density ``F^n``, ``(B, D, *spatial)``.
        density: The density ``ρ``, ``(B, 1, *spatial)``. The function clamps it to the
            smallest normal number of its dtype.
        dt: The step ``Δt``.

    Returns:
        The predicted velocity, same shape as *velocity*.
    """
    rho = density.clamp_min(dtype_tiny(density))
    return velocity + float(dt) * momentum_force / rho


def midpoint_velocity(
    velocity: Tensor,
    momentum_force: Tensor,
    density: Tensor,
    *,
    dt: float,
) -> Tensor:
    """
    Compute the midpoint velocity ``u_* = u + (Δt/2) F/ρ`` for the continuum reassembly.

    Args:
        velocity: The velocity ``u``, ``(B, D, *spatial)``.
        momentum_force: The momentum force density ``F``, ``(B, D, *spatial)``.
        density: The density ``ρ``, ``(B, 1, *spatial)``. The function clamps it to the
            smallest normal number of its dtype.
        dt: The step ``Δt``.

    Returns:
        The midpoint velocity, same shape as *velocity*.
    """
    rho = density.clamp_min(dtype_tiny(density))
    return velocity + 0.5 * float(dt) * momentum_force / rho


def average_optional(a: Tensor | None, b: Tensor | None) -> Tensor | None:
    """
    Average two optional tensors.

    Args:
        a: The first tensor, or ``None``.
        b: The second tensor, or ``None``.

    Returns:
        The mean when both are present, the one that is present when only one is, and
        ``None`` when neither is.
    """
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return 0.5 * (a + b)


def store_corrector_n_pack(
    solver: FiniteVolumeSolver,
    pack: PopulationSourcePack,
) -> None:
    """
    Keep the predictor-pass ``S^n`` of *pack* for the post-finalize corrector.

    Args:
        solver: The finite-volume solver. Its scratch receives the copies.
        pack: The population sources of the predictor pass.
    """
    scratch = solver.work.require_scratch()
    scratch.force_sf_n = None if pack.sf is None else pack.sf.detach().clone()
    scratch.force_sg_n = None if pack.sg is None else pack.sg.detach().clone()
    scratch.force_acceleration_n = (
        None if pack.acceleration is None else pack.acceleration.detach().clone()
    )
    scratch.force_energy_n = (
        None if pack.energy is None else pack.energy.detach().clone()
    )
    scratch.force_corrector_pending = True


def capture_corrector_backup(solver: FiniteVolumeSolver, fields: Fields) -> None:
    """
    Back up the cell state at physical ``t^n`` before the predictor pass.

    Args:
        solver: The finite-volume solver. It keeps the backup as ``force_corrector_backup``.
        fields: The cell carrier at ``t^n``.
    """
    solver.force_corrector_backup = TrialBackup.from_fields(
        fields=fields,
        dist_keys=solver.dist_labels,
    )


__all__ = [
    "average_optional",
    "capture_corrector_backup",
    "euler_predict_velocity",
    "midpoint_velocity",
    "store_corrector_n_pack",
]
