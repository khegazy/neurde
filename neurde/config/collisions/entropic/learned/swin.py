# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicSwinCollision, the config of the method ``swin``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "swin")``. Each ``(type, method)`` has its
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
class EntropicSwinCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The Swin Transformer-based stabilizer scaling."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["swin"] = "swin"
    # The channels of the network input. ``None`` or ``-1`` takes the number of feature
    # channels.
    in_channels: int | None = None
    # The channels of the stem and of every block. It is divisible by ``num_heads``.
    embed_dim: int
    # The number of Swin blocks, at least 1. The blocks alternate window and
    # shifted-window attention.
    depth: int
    # The number of attention heads of each block. It divides ``embed_dim``.
    num_heads: int
    # The side of an attention window, in cells, at least 2. The shifted blocks move the
    # windows by half of it, rounded down.
    window_size: int
    # The hidden width of the MLP of each block, as a multiple of ``embed_dim``.
    mlp_ratio: float
    # The dropout probability in the attention weights, the projection and the MLP of
    # each block.
    dropout: float
