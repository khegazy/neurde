# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold MLP, the learned entropic collision that predicts the scale with a dense network.

The model registers as ``mlp``. Each network architecture has its own file under
``learned/``, and ``collisions/plugins.py`` imports this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.constants import ELBM_BGK_ALPHA
from neurde.fields import Fields
from neurde.simulation.flop_formulas import dense_net_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import run_per_cell
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.utils.ml.layers import (
    DenseNet,
    bound_to_interval,
    resolve_layer_widths,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="mlp")
class MLP(LearnedEntropicBGK[EntropicMLPCollision]):
    """
    The learned entropic collision that predicts ``alpha`` of each cell with an MLP.

    The network acts on the features of one cell at a time. When the config sets a filter,
    the network runs only on the acting cells. With a run mask and no filter, it runs on
    every cell, so that a compiled step stays one graph. In both cases the cells that do
    not act take ``alpha = 2``, BGK.

    Args:
        config: The configuration of the MLP model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints
            record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("mlp_model",)

    supports_autocast = True

    mlp_model: DenseNet

    def __init__(
        self,
        config: EntropicMLPCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(
            config,
            context=context,
            logger=logger,
            lattices=lattices,
            lattice_config=lattice_config,
            site=site,
        )
        cfg = self.config

        self.mlp_model = DenseNet(
            cfg.layer_widths,
            cfg.activation,
            output_activation=cfg.output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )
        # A filter can leave out most cells. The run mask alone leaves out too few to
        # pay for a gathered step, which splits the compiled graph.
        self.gathers_acting = self.filter is not None

    @override
    def entropic_scale(self, fields: Fields) -> None:
        """
        Write ``entropic_scale`` from the MLP output of the learned features.

        With a filter, the normalizations and the network run on the acting cells
        only. With no filter, they run on every cell, on zero features outside the
        acting cells, so that a solid cell cannot make the gradients non-finite. In both
        cases the cells that do not act take ``alpha = 2``, BGK.

        Args:
            fields: The run's fields. The method also adds the FLOPs of the network.
        """
        features = self.build_features(fields)
        cells = self.acting_cells(fields)
        if cells is not None and not self.gathers_acting:
            features = torch.where(cells, features, 0.0)
        features = self.feature_normalize(
            self.gather_acting(features, cells),
            cells=None if self.gathers_acting else cells,
        )
        y = run_per_cell(self, self.mlp_model, features, flops="collision/entropic_mlp")
        delta = self.feature_denormalize(y)
        alpha = bound_to_interval(delta, *self.config.scale_bounds)
        fields.mesoscopic["entropic_scale"] = self.scatter_acting(
            alpha, cells, ELBM_BGK_ALPHA
        )

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of the dense network on *n_cells* cells."""
        widths = resolve_layer_widths(
            self.config.layer_widths, self.input_feature_channels()
        )
        return dense_net_flops(widths, n_samples=n_cells)
