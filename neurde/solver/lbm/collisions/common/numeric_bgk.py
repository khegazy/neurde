# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold NumericBGK, the stabilizer of plain BGK, registered as ``bgk``.

``collisions/__init__.py`` builds it when the stabilizer config is ``None``. The LBM
solver tests for it, to tell a stabilizer that reads the population. The file sits in
``common/`` beside ``base_stabilizer.py`` because it belongs to no family.
``collisions/plugins.py`` does not import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.stabilizer import BGKStabilizerConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
)
from neurde.solver.lbm.collisions.common.stabilizer_registry import register_stabilizer

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_stabilizer("bgk")
class NumericBGK(BaseStabilizer[BGKStabilizerConfig]):
    """
    The scale of plain BGK, ``alpha = 2`` in every cell.

    The model declares ``stability_scale`` as every stabilizer does. So a collision
    that reads a scale (the entropic one) runs with no stabilization. The stabilizer
    type ``none`` writes no scale, and such a collision refuses it at build.

    Args:
        model_config: The configuration of the model. ``dist_label`` names the population
            whose shape the scale takes.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        logger: The process log of the run.
        context: The run's context.
    """

    def __init__(
        self,
        model_config: BGKStabilizerConfig,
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
        self.dist_label = self.model_config.dist_label

    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        """
        Write ``stability_scale`` as 2 in every cell.

        The scale has shape ``(batch, 1, *grid)`` in the precision of the run.

        Args:
            fields: The run's fields.
            features: Ignored. The model reads no features.
            mask: Ignored. The model acts in every cell.
        """
        del features, mask
        ref = fields.dists[self.dist_label]
        shape = tuple(s if i != 1 else 1 for i, s in enumerate(ref.shape))
        fields.mesoscopic["stability_scale"] = 2 * torch.ones(
            shape, device=ref.device, dtype=self.numeric.dtype
        )
