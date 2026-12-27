# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ViT, the learned entropic collision whose scale is a vision transformer's.

The model attends over patches of the grid, so it sees the global spatial context. It
registers as ``vit``. Each network architecture has its own file under ``learned/``, and
``collisions/plugins.py`` imports this one. The file also holds the prediction head that
only this model uses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
import torch.nn as nn
from torch import Tensor

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.vit import EntropicViTCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.utils.ml.layers import bound_to_interval
from neurde.utils.ml.vit import PatchEmbed

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class ScalePredictionHead(nn.Module):
    """
    The head that predicts one number for each cell of each patch.

    The model maps the number onto the scale. The head outputs zero at
    initialization, so every cell starts as BGK.

    Args:
        embed_dim: The width of the embedding of a patch.
        patch_size: The side of a patch, in cells.
        dtype: The precision of the weights.
        device: The device of the weights.
    """

    patch_size: int
    head: nn.Sequential

    def __init__(
        self,
        embed_dim: int,
        patch_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size

        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, embed_dim // 4, device=device, dtype=dtype),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                embed_dim // 4, patch_size * patch_size, device=device, dtype=dtype
            ),
        )

        with torch.no_grad():
            final_linear = self.head[-1]
            assert isinstance(final_linear, nn.Linear)
            nn.init.constant_(final_linear.weight, 0.0)
            nn.init.constant_(final_linear.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        """
        Map the patch embeddings to the normalized departures of the scale.

        Args:
            x: The embeddings, shape ``(B, N_patches, embed_dim)``.

        Returns:
            The normalized departures of the scale, shape ``(B, N_patches, patch_size * patch_size)``.
        """
        return self.head(x)


@register_collision("entropic", method="vit")
class ViT(LearnedCollision[EntropicViTCollision], EntropicBGK[EntropicViTCollision]):
    """
    The learned entropic collision that predicts ``alpha`` with a vision transformer.

    A strided convolution embeds each patch of the grid. A transformer encoder attends
    over the patches, and a head predicts one number for each cell. The normalization of
    the model maps that number onto ``alpha``. The model takes a two-dimensional grid.
    It creates a learned positional embedding on the first call, from the shape of the
    grid. The patch size must divide the grid.

    Args:
        config: The configuration of the ViT model.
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
        "patch_embed",
        "transformer",
        "scale_head",
    )

    in_channels: int
    patch_size: int
    embed_dim: int
    depth: int
    num_heads: int
    mlp_dim: int
    dropout_rate: float
    nx: int | None
    ny: int | None
    patch_embed: PatchEmbed
    pos_embed: nn.Parameter | None
    transformer: nn.TransformerEncoder
    norm: nn.LayerNorm
    dropout: nn.Dropout
    scale_head: ScalePredictionHead

    def __init__(
        self,
        config: EntropicViTCollision,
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

        if cfg.in_channels == -1:
            self.in_channels = self.input_feature_channels()
        else:
            self.in_channels = cfg.in_channels
        self.patch_size = cfg.patch_size
        self.embed_dim = cfg.embed_dim
        self.depth = cfg.depth
        self.num_heads = cfg.num_heads
        self.mlp_dim = cfg.mlp_dim
        self.dropout_rate = cfg.dropout

        self.nx, self.ny = None, None

        self.patch_embed = PatchEmbed(
            self.in_channels,
            self.embed_dim,
            self.patch_size,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )

        self.pos_embed = None
        if self.nx is not None and self.ny is not None:
            num_patches = (self.nx // self.patch_size) * (self.ny // self.patch_size)
            self.pos_embed = nn.Parameter(
                self.numeric.zeros((1, num_patches, self.embed_dim))
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.mlp_dim,
            batch_first=True,
            dropout=self.dropout_rate,
            activation="gelu",
            norm_first=True,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.depth)

        self.norm = nn.LayerNorm(
            self.embed_dim, dtype=self.numeric.dtype, device=self.numeric.device
        )
        self.dropout = nn.Dropout(self.dropout_rate)

        self.scale_head = ScalePredictionHead(
            self.embed_dim,
            self.patch_size,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )

        self.apply(self._init_weights)

    def _require_grid_tiled_by_patches(self, nx: int, ny: int) -> None:
        """The patch embedding is a strided convolution: it needs a whole tiling."""
        if nx % self.patch_size or ny % self.patch_size:
            raise ValueError(
                f"vit patch_size={self.patch_size} must divide the grid "
                f"({nx}, {ny}); the patch embedding tiles it exactly"
            )

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``entropic_scale`` from the ViT output of the learned features.

        The first call fixes the grid shape. The model acts in every cell. It raises a
        :class:`ValueError` if the patch size does not divide the grid.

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
            self._require_grid_tiled_by_patches(self.nx, self.ny)

        x, (H, W) = self.patch_embed(features)

        if self.pos_embed is None:
            num_patches = x.shape[1]
            self.pos_embed = nn.Parameter(
                torch.zeros(
                    1,
                    num_patches,
                    self.embed_dim,
                    device=x.device,
                    dtype=x.dtype,
                )
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x)
        x = self.dropout(x)

        scale_patches = self.scale_head(x)

        B = x.shape[0]
        scale_patches = scale_patches.view(B, H, W, self.patch_size, self.patch_size)
        scale_patches = scale_patches.permute(0, 1, 3, 2, 4).contiguous()
        scale_input = scale_patches.view(B, 1, self.nx, self.ny)

        delta = self.feature_denormalize(scale_input)
        fields.mesoscopic["entropic_scale"] = bound_to_interval(
            delta, *self.config.scale_bounds
        )
