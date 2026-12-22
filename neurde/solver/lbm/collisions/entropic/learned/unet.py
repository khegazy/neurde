# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold UNet, the learned stabilizer that predicts the scale with a U-Net.

The network is an encoder-decoder with skip connections. The model registers as
``unet``. Each network architecture has its own file under ``learned/``, and
``collisions/plugins.py`` imports this one.

The network reads the features that ``input_dists`` and ``input_observables`` of the
model config name. Each name is a population, an observable or the output of a
calculator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.functional import interpolate

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.unet import EntropicUNetCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.utils.ml.unet import UNetBlock, get_conv_classes

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="unet")
class UNet(LearnedStabilizer[EntropicUNetCollision]):
    """
    The stabilizer that predicts the scale ``alpha`` with a U-Net.

    The encoder halves the grid at each level with a pooling layer. The decoder doubles
    it with a transposed convolution and joins the skip connection of its level. A
    skip connection and an upsampled map can differ in shape on a grid that is not a
    multiple of two. The model then interpolates the upsampled map to the shape of the skip
    connection. A final convolution gives one chart coordinate per cell.

    Args:
        model_config: The configuration of the U-Net model.
        lattice_config: The configuration of the lattice.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        site: Where the model keeps its checkpoints. The default keeps none.
        logger: The process log of the run.
        context: The run's context.
    """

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
        model_config: EntropicUNetCollision,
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

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: Tensor,
        mask: Tensor,
    ) -> None:
        """
        Write ``stability_scale`` from the U-Net output of *features*.

        The model acts in every cell.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end, shape
                ``(batch, channels, *grid)``.
            mask: Ignored.
        """
        del mask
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

        fields.mesoscopic["stability_scale"] = self.chart.alpha(logits)
