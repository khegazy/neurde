# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold MLP, the learned entropic collision that predicts the scale with a dense network.

The model registers as ``mlp``. Each network architecture has its own file under
``learned/``, and ``collisions/plugins.py`` imports this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, override

import torch
from torch import Tensor

from neurde.calculators import BaseCalculator, build_calculator
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.collisions.filters.threshold import ThresholdFilterConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.simulation.flop_formulas import dense_net_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.utils.ml.layers import DenseNet, resolve_layer_widths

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
    the network runs only where the filter is true. The other cells keep ``alpha_init``,
    which is BGK.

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

    accepts_filter: ClassVar[bool] = True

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

        filter_cfg = cfg.filter
        self.inner_filter: BaseCalculator[Any] | None = None
        self.filter_cutoff: float | None = None
        if filter_cfg is not None:
            if not isinstance(filter_cfg, ThresholdFilterConfig):
                raise ValueError("the entropic mlp takes a threshold filter")
            calculator = filter_cfg.labelled_calculator
            if calculator is None:
                raise ValueError(
                    "the entropic mlp takes a threshold filter with a calculator"
                )
            self.inner_filter = build_calculator(calculator)
            if len(self.inner_filter.outputs()) != 1:
                raise ValueError(
                    "a filter must evaluate to a single field, but "
                    f"{calculator!r} emits {self.inner_filter.labels()}"
                )
            self.filter_cutoff = filter_cfg.cutoff

        self.mlp_model = DenseNet(
            cfg.layer_widths,
            cfg.activation,
            output_activation=cfg.output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )

    @property
    def do_filter(self) -> bool:
        """Whether the config restricts the cells where the network runs."""
        return self.inner_filter is not None

    @override
    def filter(self, fields: Fields) -> Tensor:
        """
        Return the mask of the cells where the network runs.

        Without a filter in the config, the mask is true in every cell.

        Args:
            fields: The run's fields.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``. It is true where the filter
            scores at least its cutoff.
        """
        if self.inner_filter is None or self.filter_cutoff is None:
            return super().filter(fields)
        (evaluated,) = self.inner_filter.compute(fields, self).values()
        return evaluated >= self.filter_cutoff

    @override
    def entropic_scale(self, fields: Fields) -> None:
        """
        Write ``entropic_scale`` from the MLP output of the learned features.

        The network runs only on the cells that :meth:`filter` selects. Without a filter
        that is every cell.

        Args:
            fields: The run's fields. The method also adds the FLOPs of the network.
        """
        features = self.build_features(fields)
        mask = self.filter(fields)
        features = self.front_end(features)
        # Channel-last layout: (B, nx, ny, C) and (B, nx, ny, 1)
        mask = torch.movedim(mask, 1, -1).to(device=self.numeric.device)
        features = torch.movedim(features, 1, -1)
        nn_dtype = self.precision.network
        features = features.to(device=self.numeric.device, dtype=nn_dtype)
        features_shape = list(features.shape)
        output_data_shape = [*features_shape[:-1], 1]

        if self.do_filter:
            # Sparse mask: run MLP only where filter is True; unmasked cells stay BGK.
            flat_features = features.reshape(-1, features_shape[-1])
            flat_mask = mask.reshape(-1)

            with self.network_autocast():
                mlp_output = self.mlp_model(flat_features[flat_mask])

            output = self.numeric.full(output_data_shape, self.config.alpha_init)
            output.reshape(-1).masked_scatter_(flat_mask, self.chart(mlp_output[:, 0]))
        else:
            # No filter: mask is all True — flatten all grid points for the MLP.
            flat_features = features.reshape(-1, features_shape[-1])

            with self.network_autocast():
                mlp_output = self.mlp_model(flat_features)

            output = self.chart(mlp_output[:, 0]).reshape(output_data_shape)

        output = torch.movedim(output, -1, 1)
        n_samples = (
            int(mask.sum().item())
            if self.do_filter
            else features.reshape(-1, features_shape[-1]).shape[0]
        )
        add_simulation_flops(
            self, "collision/entropic_mlp", self.network_flops(max(1, n_samples))
        )
        fields.mesoscopic["entropic_scale"] = output

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of the dense network on *n_cells* cells."""
        widths = resolve_layer_widths(
            self.config.layer_widths, self.input_feature_channels()
        )
        return dense_net_flops(widths, n_samples=n_cells)
