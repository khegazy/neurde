# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicEntropyLimiterCollision, the config of the method ``entropy_limiter``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "entropy_limiter")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    NumericCollision,
)
from neurde.config.collisions.entropic.entropic import EntropicBGKCollision


@COLLISION_CONFIGS.register
class EntropicEntropyLimiterCollision(EntropicBGKCollision, NumericCollision):
    """The nonequilibrium-entropy limiter ([@Brownlee2008])."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["entropy_limiter"] = "entropy_limiter"
    # trim: a cell above `threshold` is equilibrated (Ehrenfests' steps).
    # homothety: its departure from equilibrium is scaled back to the threshold's.
    # median: its departure is scaled to the median of its neighbours', when that is smaller.
    # smooth: its departure is scaled by 1 / (1 + steepness * dS ** exponent) in every cell.
    mode: Literal["trim", "homothety", "median", "smooth"]
    # The nonequilibrium entropy `delta` above which a cell is limited (every mode
    # but smooth).
    threshold: float = Field(default=1e-3, gt=0.0)
    # The coefficient of ``dS ** exponent`` in the factor ``1 / (1 + steepness * dS **
    # exponent)``. Only the ``smooth`` mode reads it.
    steepness: float = Field(default=1.0, gt=0.0)
    # The power of ``dS`` in that factor, as above. Only the ``smooth`` mode reads it.
    exponent: float = Field(default=1.0, gt=0.0)
    # The populations the model reads, each with its equilibrium, such as ``F`` and
    # ``Feq``. The model needs at least one population with its equilibrium.
    input_dists: list[str]
