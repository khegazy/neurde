# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stabilizer of the KBC collision, from the entropy.

``KBCStabilizer`` is registered as ``kbc``. The KBC collision
(:mod:`neurde.solver.lbm.collisions.kbc.kbc`) splits a departure from equilibrium into a
shear part ``ds`` and a higher-order part ``dh``. It relaxes ``dh`` at the rate
``beta gamma``. The entropy says which ``gamma`` that is [@Bosch2015, Eq. 37]. At the first order in ``ds / f_eq`` and ``dh / f_eq``
([@Bosch2015, Eq. 39]), ``gamma``
is explicit. It uses the two entropic scalar products that the collision hands over::

    gamma = 1 / beta - (2 - 1 / beta) <ds|dh> / <dh|dh>

The file stays apart from ``kbc.py`` so that a learned model can replace it. The
stabilizer writes ``gamma`` as ``stability_scale``. The value 2 is BGK, as for the
``alpha`` of the entropic collision. So a learned model that writes a scale around 2
takes the place of this one. Only ``collisions.plugins`` imports the file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.collisions.kbc.numeric.closed_form import KBCClosedFormCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.units.relaxation import relaxation_rate

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("KBC", method="closed_form")
class KBCStabilizer(BaseStabilizer[KBCClosedFormCollision]):
    """
    The stabilizer of the KBC collision, which sets ``gamma`` from the entropy.

    Args:
        model_config: The ``stabilizer:`` block. Its ``rule`` and ``bound`` select the
            regularized rule and the contraction bound.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from ``lattice_config``.
        logger: The process logger.
        context: The context of the run.

    Attributes:
        reads: The mesoscopic variables that the stabilizer reads. They are the two
            entropic scalar products ``<ds|dh>`` and ``<dh|dh>`` of the collision.
    """

    reads = frozenset({"kbc_shear_ghost", "kbc_ghost_ghost"})

    def __init__(
        self,
        model_config: KBCClosedFormCollision,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
        )
        self.regularized = self.model_config.rule == "regularized"
        self.contraction_bound = self.model_config.bound == "contraction"

    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        """
        Write ``gamma`` of every cell into ``fields.mesoscopic["stability_scale"]``.

        The method reads the scalar products ``kbc_shear_ghost`` (``<ds|dh>``) and
        ``kbc_ghost_ghost`` (``<dh|dh>``) and the ``time_scale``. A cell with
        ``<dh|dh> = 0`` is at equilibrium or at its shear part. There ``dh = 0`` and
        ``gamma`` is moot. The collision multiplies the higher-order part by
        ``1 - beta gamma`` at each step. The setting ``bound: contraction`` keeps
        ``gamma`` where that factor is at most 1 in magnitude, that is
        ``0 <= beta gamma <= 2``. The paper has no such bound. The setting
        ``rule: regularized`` sets ``gamma = 1 / beta``.

        Args:
            fields: The run's fields. The method reads and writes their mesoscopic
                leaves.
            features: Unused. A numeric model has no learned input.
            mask: Unused. A KBC stabilizer acts in every cell.
        """
        del features, mask
        shear_ghost = fields.mesoscopic["kbc_shear_ghost"]
        ghost_ghost = fields.mesoscopic["kbc_ghost_ghost"]
        beta = 0.5 * torch.broadcast_to(
            relaxation_rate(fields.mesoscopic["time_scale"]), shear_ghost.shape
        )
        if self.regularized:
            gamma = 1.0 / beta
        else:
            gamma = 1.0 / beta - (2.0 - 1.0 / beta) * shear_ghost / (
                self.numeric.clamp_floor(ghost_ghost)
            )
            if self.contraction_bound:
                gamma = torch.minimum(gamma.clamp_min(0.0), 2.0 / beta)
        fields.mesoscopic["stability_scale"] = gamma
