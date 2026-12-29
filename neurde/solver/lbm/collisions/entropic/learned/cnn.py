# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold CNN, the learned entropic collision that predicts the scale with a CNN.

The network has a convolutional stack and a dense head. The model registers as ``cnn``.
Each network architecture has its own file under ``learned/``, and ``collisions/plugins.py``
imports this one.

The network reads the features that ``input_dists`` and ``input_observables`` of the
model config name. Each name is a population, an observable or the output of a
calculator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.cnn import EntropicCNNCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.utils.ml.layers import (
    ConvNet,
    DenseNet,
    bound_to_interval,
    resolve_layer_widths,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="cnn")
class CNN(LearnedCollision[EntropicCNNCollision], EntropicBGK[EntropicCNNCollision]):
    """
    The learned entropic collision that predicts the scale ``alpha`` with a CNN.

    A convolutional stack reads the features. A dense head maps its output to the
    normalized departure of ``alpha`` from ``alpha_init``.

    Args:
        config: The configuration of the CNN model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints
            record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    accepts_filter: ClassVar[bool] = False
    """The network couples the cells of the grid (a convolution, attention or a
    normalization over the grid), so it cannot skip a cell and refuses a filter."""

    compile_targets: ClassVar[tuple[str, ...]] = ("conv_model", "mlp_model")

    supports_autocast = True

    def __init__(
        self,
        config: EntropicCNNCollision,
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

        conv_filters = resolve_layer_widths(
            cfg.conv_filters,
            self.input_feature_channels(),
        )

        self.conv_model = ConvNet(
            conv_filters,
            cfg.conv_kernels,
            cfg.conv_activation,
            N_dims=self.context.grid.D,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )
        self.mlp_model = DenseNet(
            cfg.mlp_widths,
            cfg.mlp_activation,
            output_activation=cfg.mlp_output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``entropic_scale`` from the CNN output of the learned features.

        The model acts in every cell.

        Args:
            fields: The run's fields.
            features: The features, before any normalization.
            cells: The cells that hold fluid, for the statistics of the
                normalization, or ``None`` for every cell.
        """
        assert features is not None  # a learned collision has features
        features = self.feature_normalize(features, cells=cells)
        nn_dtype = self.precision.network
        features = features.to(dtype=nn_dtype)

        with self.network_autocast():
            conv_output = self.conv_model(features)
            mlp_output = self.mlp_model(conv_output)

        delta = self.feature_denormalize(mlp_output)
        fields.mesoscopic["entropic_scale"] = bound_to_interval(
            delta, *self.config.scale_bounds
        )
