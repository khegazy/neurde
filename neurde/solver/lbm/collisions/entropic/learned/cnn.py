# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold CNN, the learned stabilizer that predicts the scale with a CNN.

The network has a convolutional stack and a dense head. The model registers as ``cnn``.
Each network architecture has its own file under ``learned/``, and ``collisions/plugins.py``
imports this one.

The network reads the features that ``input_dists`` and ``input_observables`` of the
model config name. Each name is a population, an observable or the output of a
calculator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.cnn import EntropicCNNCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.utils.ml.layers import ConvNet, DenseNet, resolve_layer_widths

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="cnn")
class CNN(LearnedStabilizer[EntropicCNNCollision]):
    """
    The stabilizer that predicts the scale ``alpha`` with a CNN.

    A convolutional stack reads the features. A dense head maps its output to the chart
    coordinate. The chart turns the coordinate into ``alpha``.

    Args:
        model_config: The configuration of the CNN model.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        site: Where the model keeps its checkpoints. The default keeps none.
        logger: The process log of the run.
        context: The run's context.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("conv_model", "mlp_model")

    supports_autocast = True

    def __init__(
        self,
        model_config: EntropicCNNCollision,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        site: CheckpointSite = NO_CHECKPOINTS,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            site=site,
            logger=logger,
            context=context,
        )
        cfg = self.model_config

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

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """
        Write ``stability_scale`` from the CNN output of *features*.

        The model acts in every cell.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end.
            mask: Ignored.
        """
        del mask
        nn_dtype = self.precision.network
        features = features.to(dtype=nn_dtype)

        with self.network_autocast():
            conv_output = self.conv_model(features)
            mlp_output = self.mlp_model(conv_output)

        fields.mesoscopic["stability_scale"] = self.chart.alpha(mlp_output)
