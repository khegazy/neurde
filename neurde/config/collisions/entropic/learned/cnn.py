# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicCNNCollision, the config of the method ``cnn``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "cnn")``. Each ``(type, method)`` has its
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
class EntropicCNNCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The CNN-based stabilizer scaling."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["cnn"] = "cnn"
    # The channel counts of the convolution stack, input first and output last. A ``-1``
    # stands for the number of feature channels.
    conv_filters: list[int]
    # The kernel size of the convolutions: one size for every layer, or one size for
    # each layer.
    conv_kernels: int | list[int]
    # The widths of the dense head on the convolution output, input first. The first
    # width equals the last entry of ``conv_filters``.
    mlp_widths: list[int]
    # The activation between convolutions: ``tanh``, ``relu``, ``gelu`` or ``selu``, in
    # any case.
    conv_activation: str = "relu"
    # The activation between the layers of the head, from the same names.
    mlp_activation: str = "relu"
    # The activation after the last layer of the head. ``None`` adds none.
    mlp_output_activation: str | None = None
