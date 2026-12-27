# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicNewtonCollision, the config of the method ``newton``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "newton")``. Each ``(type, method)`` has its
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
class EntropicNewtonCollision(EntropicBGKCollision, NumericCollision):
    """The entropic stability criterion, with no learned parameters."""

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["newton"] = "newton"
    # The solve runs outside the compiler, so gathering the acting cells splits no graph
    # and saves the solve of the others.
    evaluate_on_filtered: bool = True
    # uint8 cell maps when store_cell_maps / record_cell_maps: keep <= 255.
    max_iterations: int = 20
    # Tolerance on the Newton step in alpha. It is sqrt(machine eps) when unset.
    tol: float | None = None
    # A population and its equilibrium, such as ``F`` and ``Feq``, in either order. The
    # model needs exactly these two.
    input_dists: list[str]
