# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BGKCollision, the config of the BGK collision.

It registers with ``COLLISION_CONFIGS`` as ``("BGK", None)``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    CollisionConfigBase,
    NumericCollision,
)


@COLLISION_CONFIGS.register
class BGKCollision(CollisionConfigBase, NumericCollision):
    """The collision that relaxes each population toward equilibrium at ``1 / tau``."""

    # The tag that selects this config in ``COLLISION_CONFIGS``.
    type: Literal["BGK"] = "BGK"
