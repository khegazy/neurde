# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicViTCollision, the config of the method ``vit``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "vit")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedStabilizerConfig,
)


@COLLISION_CONFIGS.register
class EntropicViTCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The ViT-based stabilizer scaling."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["vit"] = "vit"
    # The channels of the network input. ``-1`` takes the number of feature channels.
    in_channels: int = -1
    # The side of a square patch, in cells. It divides both sizes of the grid.
    patch_size: int
    # The width of the embedding of a patch, which is also the width of the transformer.
    # It is divisible by ``num_heads``.
    embed_dim: int
    # The number of transformer encoder layers.
    depth: int
    # The number of attention heads of each layer.
    num_heads: int
    # The hidden width of the feed-forward network of each encoder layer.
    mlp_dim: int
    # The dropout probability in the encoder layers and after their final norm.
    dropout: float = 0.1
