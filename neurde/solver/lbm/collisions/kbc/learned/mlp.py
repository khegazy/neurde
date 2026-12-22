# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold KBCMLP, the learned KBC collision that predicts ``gamma`` with a dense network.

The realization registers as ``("KBC", "mlp")``. Each network architecture has its own
file under ``learned/``, and ``collisions/plugins.py`` imports this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.kbc.learned.mlp import KBCMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.simulation.flop_formulas import dense_net_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.kbc.kbc import LearnedKBC
from neurde.utils.ml.layers import DenseNet, resolve_layer_widths

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("KBC", method="mlp")
class KBCMLP(LearnedKBC[KBCMLPCollision]):
    """
    The KBC collision that predicts ``gamma`` of each cell with an MLP.

    The network acts on the features of one cell at a time, in every cell. It is built
    after the front end and the chart, as the entropic MLP is, so a fixed seed gives the
    weights that the entropic MLP has on the same features.

    Args:
        config: The configuration of the MLP.
        context: The run's context.
        logger: The process log of the run.
        lattices: The lattice of each population, by label. It must hold ``F``.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("mlp_model",)

    supports_autocast = True

    mlp_model: DenseNet

    def __init__(
        self,
        config: KBCMLPCollision,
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
        self.mlp_model = DenseNet(
            config.layer_widths,
            config.activation,
            output_activation=config.output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )

    @override
    def predict_scale(self, fields: Fields, *, features: torch.Tensor) -> None:
        """
        Write ``entropic_scale`` from the MLP output of *features*.

        Args:
            fields: The run's fields. The method also adds the FLOPs of the network.
            features: The learned input, after the front end, shape
                ``(batch, channels, *grid)``.
        """
        # Channel-last layout: (B, nx, ny, C) and (B, nx, ny, 1).
        features = torch.movedim(features, 1, -1).to(
            device=self.numeric.device, dtype=self.precision.network
        )
        flat_features = features.reshape(-1, features.shape[-1])
        with self.network_autocast():
            mlp_output = self.mlp_model(flat_features)
        gamma = self.chart(mlp_output[:, 0]).reshape(*features.shape[:-1], 1)

        add_simulation_flops(
            self,
            "collision/kbc_mlp",
            self.network_flops(max(1, flat_features.shape[0])),
        )
        fields.mesoscopic["entropic_scale"] = torch.movedim(gamma, -1, 1)

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of the dense network on *n_cells* cells."""
        widths = resolve_layer_widths(
            self.config.layer_widths, self.input_feature_channels()
        )
        return dense_net_flops(widths, n_samples=n_cells)
