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

from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn as nn
from torch import Tensor

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.entropic.learned.vit import EntropicViTCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.utils.ml.vit import PatchEmbed

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class StabilizerPredictionHead(nn.Module):
    """
    The head that predicts a chart coordinate for each cell of each patch.

    The chart of the model maps the coordinate onto the scale. The head outputs zero at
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
        Map the patch embeddings to chart coordinates.

        Args:
            x: The embeddings, shape ``(B, N_patches, embed_dim)``.

        Returns:
            The chart coordinates, shape ``(B, N_patches, patch_size * patch_size)``.
        """
        return self.head(x)


@register_collision("entropic", method="vit")
class ViT(LearnedEntropicBGK[EntropicViTCollision]):
    """
    The learned entropic collision that predicts ``alpha`` with a vision transformer.

    A strided convolution embeds each patch of the grid. A transformer encoder attends
    over the patches, and a head predicts a chart coordinate for each cell. The chart of
    the model maps the coordinate onto ``alpha``. The model takes a two-dimensional grid.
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

    compile_targets: ClassVar[tuple[str, ...]] = (
        "patch_embed",
        "transformer",
        "stabilizer_head",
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
    stabilizer_head: StabilizerPredictionHead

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

        self.stabilizer_head = StabilizerPredictionHead(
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

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: Tensor,
        mask: Tensor,
    ) -> None:
        """
        Write ``entropic_scale`` from the ViT output of *features*.

        The first call fixes the grid shape. The model acts in every cell. It raises a
        :class:`ValueError` if the patch size does not divide the grid.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end, shape
                ``(batch, channels, nx, ny)``.
            mask: Ignored.
        """
        del mask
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

        stabilizer_patches = self.stabilizer_head(x)

        B = x.shape[0]
        stabilizer_patches = stabilizer_patches.view(
            B, H, W, self.patch_size, self.patch_size
        )
        stabilizer_patches = stabilizer_patches.permute(0, 1, 3, 2, 4).contiguous()
        scale_input = stabilizer_patches.view(B, 1, self.nx, self.ny)

        fields.mesoscopic["entropic_scale"] = self.chart.alpha(scale_input)
