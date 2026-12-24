# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define TauNetCollision, the config of the method ``tau_net``.

It registers with ``COLLISION_CONFIGS`` as ``("learned_relaxation_rate", "tau_net")``.
Each ``(type, method)`` has its own module, so that the config tree mirrors the solver's
``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRateCollision,
)


@COLLISION_CONFIGS.register
class TauNetCollision(LearnedRelaxationRateCollision):
    """
    A learned viscosity ratio, whose relaxation time gives the rate.

    The relaxation time is ``tau = 1/2 + (tau_0 - 1/2) exp(net)``, and the rate is
    ``1 / tau``. The net learns the log of the ratio, so ``tau > 1/2`` by construction and
    ``net = 0`` is the physical ``tau_0``. The last layer starts at zero. A kernel above 1
    reads the features of the neighbours, which a decomposed domain does not exchange.
    """

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["tau_net"] = "tau_net"
    layer_widths: list[int] = Field(default_factory=lambda: [-1, 32, 32, 1])
    """
    The convolution widths.

    A leading -1 is the input channel count, and the last is 1.
    """
    # The convolution kernel size, in cells. An int serves every layer, and a list gives
    # one size per layer.
    kernel_size: int | list[int] = 3
    # The name of the activation between the convolutions. The last convolution has
    # none.
    activation: str = "gelu"
    log_clamp: float = Field(default=15.0, gt=0.0)
    """
    The clamp ``+-log_clamp`` on the log ratio, applied before ``exp``.

    The clamp only guards overflow. ``exp(15)`` is 3e6.
    """

    @model_validator(mode="after")
    def _one_log_ratio_channel(self) -> TauNetCollision:
        if self.layer_widths[-1] != 1:
            raise ValueError(
                f"collision.layer_widths ends in 1 (one log-ratio channel), "
                f"got {self.layer_widths}"
            )
        return self
