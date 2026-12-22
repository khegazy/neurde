# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicUNetCollision, the config of the method ``unet``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "unet")``. Each ``(type, method)`` has its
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
class EntropicUNetCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The U-Net-based stabilizer scaling."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["unet"] = "unet"
    # The channels of the network input. ``None`` or ``-1`` takes the number of feature
    # channels.
    in_channels: int | None = None
    # The channels of each encoder level, from the finest to the coarsest. The
    # bottleneck has twice the last entry. The decoder mirrors the list.
    features: list[int]
    # Whether a batch norm follows each convolution. ``None`` means true.
    use_batch_norm: bool | None = None
