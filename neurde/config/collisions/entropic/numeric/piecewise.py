# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicPiecewiseCollision, the config of the method ``piecewise``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "piecewise")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    NumericCollision,
)
from neurde.config.collisions.entropic.entropic import EntropicBGKCollision


@COLLISION_CONFIGS.register
class EntropicPiecewiseCollision(EntropicBGKCollision, NumericCollision):
    """The piecewise linear stability scaling, set by tolerance thresholds."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["piecewise"] = "piecewise"
    # The populations the model reads, each with its equilibrium, such as ``F`` and
    # ``Feq``. A config without it is a validation error.
    input_dists: list[str]
    # The upper edges of the bands of ``stability_eps``, the relative departure from
    # equilibrium (dimensionless). They rise strictly.
    tolerances: list[float]
    # The stability scale of each band, one per tolerance. A cell below
    # ``tolerances[i]`` and not below the previous one takes ``scales[i]``. A cell at or
    # above the last tolerance takes ``2 tau``.
    scales: list[float]
