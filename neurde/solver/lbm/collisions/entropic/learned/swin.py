# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold Swin, the learned entropic collision whose scale is a Swin transformer's.

The model uses shifted-window self-attention [@Liu2021]. It has no absolute
positional encoding, only a relative bias inside each window. So the weights transfer
across spatial resolutions when ``window_size`` is fixed. The model registers as
``swin``. Each network architecture has its own file under ``learned/``, and
``collisions/plugins.py`` imports this one.

References:
  - [@Liu2021]: The shifted-window block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch.nn as nn

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.swin import EntropicSwinCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.utils.ml.layers import bound_to_interval
from neurde.utils.ml.swin import SwinBlock

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("entropic", method="swin")
class Swin(LearnedCollision[EntropicSwinCollision], EntropicBGK[EntropicSwinCollision]):
    """
    The learned entropic collision that predicts ``alpha`` with a Swin transformer.

    The blocks alternate between window attention (W-MSA) and shifted-window attention
    (SW-MSA), with a relative window bias and no absolute positional encoding. The stem is
    a convolution with stride 1. So the spatial grid keeps its resolution for the sparse
    ``alpha`` field. There is no patch downsampling and no bilinear upsampling. The model
    takes a two-dimensional grid.

    Args:
        config: The configuration of the Swin model.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints
            record.
        site: Where the collision keeps its checkpoints. The default keeps none.

    Raises:
        ValueError: If ``window_size`` is below 2, ``depth`` is below 1 or the number of
            input channels is below 1.
    """

    accepts_filter: ClassVar[bool] = False
    """The network couples the cells of the grid (a convolution, attention or a
    normalization over the grid), so it cannot skip a cell and refuses a filter."""

    compile_targets: ClassVar[tuple[str, ...]] = ("blocks", "head")

    supports_autocast = True

    in_channels: int
    embed_dim: int
    depth: int
    num_head: int
    window_size: int
    shift_size: int
    mlp_ratio: float
    dropout: float
    nx: int | None
    ny: int | None
    stem: nn.Sequential
    blocks: nn.ModuleList
    norm: nn.LayerNorm
    head: nn.Conv2d

    def __init__(
        self,
        config: EntropicSwinCollision,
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

        configured_in_channels = cfg.in_channels if cfg.in_channels is not None else -1
        if configured_in_channels == -1:
            self.in_channels = self.input_feature_channels()
        else:
            self.in_channels = configured_in_channels
        self.embed_dim = cfg.embed_dim
        self.depth = cfg.depth
        self.num_head = cfg.num_heads
        self.window_size = cfg.window_size
        self.mlp_ratio = cfg.mlp_ratio
        self.dropout = cfg.dropout
        if self.window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {self.window_size}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {self.in_channels}")

        # Shifted blocks need window_size // 2; disable shift if depth == 1.
        self.shift_size = self.window_size // 2

        self.nx, self.ny = None, None

        # Resolution-preserving stem (no absolute PE).
        self.stem = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.embed_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                device=self.numeric.device,
                dtype=self.numeric.dtype,
            ),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList()
        for i in range(self.depth):
            shift = 0 if (i % 2 == 0) else self.shift_size
            self.blocks.append(
                SwinBlock(
                    self.embed_dim,
                    self.num_head,
                    window_size=self.window_size,
                    shift_size=shift,
                    mlp_ratio=self.mlp_ratio,
                    dropout=self.dropout,
                    dtype=self.numeric.dtype,
                    device=self.numeric.device,
                )
            )

        self.norm = nn.LayerNorm(
            self.embed_dim, device=self.numeric.device, dtype=self.numeric.dtype
        )
        self.head = nn.Conv2d(
            self.embed_dim,
            1,
            kernel_size=1,
            padding=0,
            device=self.numeric.device,
            dtype=self.numeric.dtype,
        )
        nn.init.zeros_(self.head.weight)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

        logger.info(
            "Swin collision: windowed+shifted attention "
            f"(embed_dim={self.embed_dim}, depth={self.depth}, "
            f"num_heads={self.num_head}, window_size={self.window_size}, "
            f"shift_size={self.shift_size}, "
            f"alpha=[{cfg.alpha_min:g},{cfg.alpha_max:g}])"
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
        Write ``entropic_scale`` from the Swin output of the learned features.

        The model acts in every cell. The features have shape ``(batch, channels, nx,
        ny)``.

        Args:
            fields: The run's fields.
            features: The features, before any normalization.
            cells: The cells that hold fluid, for the statistics of the
                normalization, or ``None`` for every cell.
        """
        assert features is not None  # a learned collision has features
        features = self.feature_normalize(features, cells=cells)
        if self.nx is None or self.ny is None:
            self.nx = features.shape[-2]
            self.ny = features.shape[-1]

        nn_dtype = self.precision.network
        features = features.to(dtype=nn_dtype)

        with self.network_autocast():
            x = self.stem(features)
            for blk in self.blocks:
                x = blk(x)
            # LN over channels at each spatial site.
            x = x.permute(0, 2, 3, 1).contiguous()
            x = self.norm(x)
            x = x.permute(0, 3, 1, 2).contiguous()
            logits = self.head(x)

        delta = self.feature_denormalize(logits)
        fields.mesoscopic["entropic_scale"] = bound_to_interval(
            delta, *self.config.scale_bounds
        )
