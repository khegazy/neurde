# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicMLPCollision, the config of the method ``mlp``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "mlp")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision


@COLLISION_CONFIGS.register
class EntropicMLPCollision(LearnedEntropicBGKCollision):
    """The entropic collision whose scale an MLP predicts."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["mlp"] = "mlp"
    # The widths of the dense layers, input first and output last. A ``-1`` stands for
    # the number of feature channels.
    layer_widths: list[int]
    # The activation between layers: ``tanh``, ``relu``, ``gelu`` or ``selu``, in any
    # case.
    activation: str = "relu"
    # The activation after the last layer, from the same names. ``None`` adds none.
    output_activation: str | None = None
