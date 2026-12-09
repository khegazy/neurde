# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The effective-viscosity ratio ``nu_e / nu`` of a homogenized medium, from its porosity.

The ratio is the Bruggeman law with a floor, so a blocked cell keeps a finite value. A solver
applies the ratio to its viscous time. The lattice step applies it to ``tau - 1/2``
(:func:`~neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity.tau_of_viscosity_ratio`).
The finite-volume step applies it to the time the physics gives. The closure adds ``(J - 1)``
times that time (:class:`~neurde.solver.finite_volume.subgrid.added.AddedViscosity`).

The file is separate because both solver families import ``bruggeman_ratio`` and may not import
each other. ``neurde.subgrid`` sits below both in ``scripts/layering.py``. The shared ratio
belongs here and in neither family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.config.components.subgrid import BruggemanEffectiveViscosity


def bruggeman_ratio(porosity: Tensor, config: BruggemanEffectiveViscosity) -> Tensor:
    """
    Return the Bruggeman ratio ``nu_e / nu = eps^-exponent`` of each cell.

    [@Bruggeman1935] gives the law. The function floors the porosity at ``porosity_floor``, so a
    blocked cell has a large finite viscosity.

    Args:
        porosity: The fluid volume fraction ``eps`` of each cell.
        config: The exponent and the porosity floor of the law.

    Returns:
        The viscosity ratio of each cell, same shape as *porosity*.
    """
    return porosity.clamp_min(config.porosity_floor).pow(-config.exponent)
