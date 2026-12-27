# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold UNet, the learned entropic collision that predicts the scale with a U-Net.

The network is an encoder-decoder with skip connections. The model registers as
``unet``. Each network architecture has its own file under ``learned/``, and
``collisions/plugins.py`` imports this one.

The network reads the features that ``input_dists`` and ``input_observables`` of the
model config name. Each name is a population, an observable or the output of a
calculator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.functional import interpolate

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.unet import EntropicUNetCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.utils.ml.layers import bound_to_interval
from neurde.utils.ml.unet import UNetBlock, get_conv_classes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="unet")
class UNet(LearnedCollision[EntropicUNetCollision], EntropicBGK[EntropicUNetCollision]):
    """
    The learned entropic collision that predicts the scale ``alpha`` with a U-Net.

    The encoder halves the grid at each level with a pooling layer. The decoder doubles
    it with a transposed convolution and joins the skip connection of its level. A
    skip connection and an upsampled map can differ in shape on a grid that is not a
    multiple of two. The model then interpolates the upsampled map to the shape of the skip
    connection. A final convolution gives one number per cell.

    Args:
        config: The configuration of the U-Net model.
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

    compile_targets: ClassVar[tuple[str, ...]] = (
        "downs",
        "ups",
        "bottleneck",
        "final_conv",
    )

    supports_autocast = True

    in_channels: int
    out_channels: int
    features: list[int]
    downs: nn.ModuleList
    ups: nn.ModuleList
    pool: nn.Module
    bottleneck: UNetBlock
    final_conv: nn.Module

    def __init__(
        self,
        config: EntropicUNetCollision,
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

        # Use explicit in_channels if provided; otherwise infer from input config.
        configured_in_channels = cfg.in_channels if cfg.in_channels is not None else -1
        if configured_in_channels == -1:
            self.in_channels = self.input_feature_channels()
        else:
            self.in_channels = configured_in_channels
        self.out_channels = 1
        self.features = list(cfg.features)
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        conv_cls, conv_trans_cls, _, pool_cls = get_conv_classes(self.context.grid.D)
        self.pool = pool_cls(kernel_size=2, stride=2)

        use_batch_norm = cfg.use_batch_norm if cfg.use_batch_norm is not None else True

        # Down path (encoder)
        in_ch = self.in_channels
        for feat in self.features:
            self.downs.append(
                UNetBlock(
                    in_ch,
                    feat,
                    self.context.grid.D,
                    self.numeric.device,
                    self.numeric.dtype,
                    use_batch_norm=use_batch_norm,
                )
            )
            in_ch = feat

        # Bottleneck
        self.bottleneck = UNetBlock(
            self.features[-1],
            self.features[-1] * 2,
            self.context.grid.D,
            self.numeric.device,
            self.numeric.dtype,
            use_batch_norm=use_batch_norm,
        )

        # Up path (decoder)
        reversed_features = list(reversed(self.features))
        for i, feat in enumerate(reversed_features):
            if i == 0:
                # First upconv from bottleneck (features[-1]*2 -> features[-1])
                self.ups.append(
                    conv_trans_cls(
                        self.features[-1] * 2,
                        feat,
                        kernel_size=2,
                        stride=2,
                        device=self.numeric.device,
                        dtype=self.numeric.dtype,
                    )
                )
            else:
                prev_feat = reversed_features[i - 1]
                self.ups.append(
                    conv_trans_cls(
                        prev_feat,
                        feat,
                        kernel_size=2,
                        stride=2,
                        device=self.numeric.device,
                        dtype=self.numeric.dtype,
                    )
                )

            # After concat: feat (upconv) + feat (skip) = feat*2 -> feat
            self.ups.append(
                UNetBlock(
                    feat * 2,
                    feat,
                    self.context.grid.D,
                    self.numeric.device,
                    self.numeric.dtype,
                    use_batch_norm=use_batch_norm,
                )
            )

        self.final_conv = conv_cls(
            self.features[0],
            self.out_channels,
            kernel_size=1,
            device=self.numeric.device,
            dtype=self.numeric.dtype,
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
        Write ``entropic_scale`` from the U-Net output of the learned features.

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
            skip_connections: list[Tensor] = []

            for down in self.downs:
                features = down(features)
                skip_connections.append(features)
                features = self.pool(features)

            features = self.bottleneck(features)

            skip_connections = skip_connections[::-1]

            for idx in range(0, len(self.ups), 2):
                features = self.ups[idx](features)
                skip_connection = skip_connections[idx // 2]

                if features.shape != skip_connection.shape:
                    interp_mode = {1: "linear", 2: "bilinear", 3: "trilinear"}.get(
                        self.context.grid.D, "bilinear"
                    )
                    features = interpolate(
                        features,
                        size=skip_connection.shape[2:],
                        mode=interp_mode,
                        align_corners=False,
                    )

                features = torch.cat((skip_connection, features), dim=1)
                features = self.ups[idx + 1](features)

            logits = self.final_conv(features)

        delta = self.feature_denormalize(logits)
        fields.mesoscopic["entropic_scale"] = bound_to_interval(
            delta, *self.config.scale_bounds
        )
