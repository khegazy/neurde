# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base of the effective-viscosity closures of a homogenized medium.

The file holds ``EffectiveViscosity`` and ``tau_of_viscosity_ratio``. The registry, the
closures and the learned relaxation rate (``tau_of_viscosity_ratio``) import it, so it
sits apart from them.

A flow averaged over the pore space of a medium whose grains the grid does not resolve
has a viscous term. Its coefficient is not the fluid's. That coefficient is the
effective viscosity of the Brinkman equation ([@Brinkman1949]). [@Guo2002b] writes its
ratio to the fluid's as ``J = nu_e / nu``. A closure here gives that ratio per cell from
the medium's ``porosity``. The solver applies it to the relaxation time before the eddies'
closure and the boundary floor (:meth:`neurde.solver.lbm.solver.LBMSolver.collide`).

The closures scale the viscosity: ``tau = 1/2 + (tau_0 - 1/2) r`` with ``r > 0``. Then
``tau > 1/2`` whatever the closure asks (:func:`tau_of_viscosity_ratio`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.solver.lbm.subgrid.time_scale_closure import TimeScaleClosure

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


class EffectiveViscosity[ConfigT](TimeScaleClosure):
    """
    The ratio of a medium's effective viscosity to the fluid's, per cell.

    Args:
        config: The closure's settings.
        numeric: The device and the precision of the run.
    """

    config: ConfigT

    def __init__(self, config: ConfigT, numeric: Numeric) -> None:
        super().__init__(numeric)
        self.config = config


def tau_of_viscosity_ratio(tau_0: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
    """
    Compute the relaxation time of a viscosity *ratio* times the physical one.

    The relaxation time is ``tau = 1/2 + (tau_0 - 1/2) ratio``, with ``nu = theta (tau - 1/2)``.

    Args:
        tau_0: The relaxation time of the physical viscosity.
        ratio: The viscosity ratio, positive.

    Returns:
        The relaxation time ``tau``. It exceeds 1/2 for a positive *ratio*.
    """
    return 0.5 + (tau_0 - 0.5) * ratio
