# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base of the effective-viscosity closures of a homogenized medium.

The file holds ``EffectiveViscosity``, ``ClosureContext`` and ``tau_of_viscosity_ratio``.
The registry and both closures import it, so it sits apart from them.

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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.solver.lbm.subgrid.time_scale_closure import TimeScaleClosure

if TYPE_CHECKING:
    from neurde.config.common.lattice import LatticeConfig
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.solver.lbm.collisions.common.base_stabilizer import LearnedStabilizer


@dataclass(frozen=True)
class ClosureContext:
    """
    What a closure is built from.

    It holds the run's objects and where a learned closure keeps its checkpoints.

    Args:
        numeric: The device and the precision of the run.
        lattice_config: The lattice configuration of the case.
        lattice: The lattice of the solver.
        logger: The process log of the run.
        context: The context of the run.
        device: The device the closure's network runs on.
        site: Where a learned closure keeps its checkpoints. The default keeps none.
    """

    numeric: Numeric
    lattice_config: LatticeConfig
    lattice: Lattice
    logger: NeurdeProcessLog
    context: NeurdeContext
    device: torch.device
    site: CheckpointSite = NO_CHECKPOINTS


class EffectiveViscosity[ConfigT](TimeScaleClosure):
    """
    The ratio of a medium's effective viscosity to the fluid's, per cell.

    Args:
        config: The closure's settings.
        ctx: What the closure is built from. The closure takes its ``numeric``.
    """

    config: ConfigT

    def __init__(self, config: ConfigT, ctx: ClosureContext) -> None:
        super().__init__(ctx.numeric)
        self.config = config

    @property
    def learned(self) -> LearnedStabilizer[Any] | None:
        """
        The learned component this closure holds, or ``None`` for a closed form.

        The checkpoints, the precision policy and the statistics of the run read it.
        """
        return None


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
