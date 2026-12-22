# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define FullyLearnedCollision, the base of the configs of a collision a network computes.

It is not registered: a block names its method, such as ``corbetta``. The name is not
``LearnedCollisionBase`` so that the config is not taken for the solver class.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from neurde.config.collisions.common.base_collision import CollisionConfigBase


class FullyLearnedCollision(CollisionConfigBase):
    """
    A collision that a network computes whole, for the populations it names.

    A population that it does not name is relaxed by the case's collision.
    """

    # The family that selects this config in ``COLLISION_CONFIGS``, with the method.
    type: Literal["learned"] = "learned"
    # The labels of the populations that the network relaxes, such as ``[F, G]``. Each is
    # an unsigned scalar population of the physics (``runtime/run_checks.py``).
    populations: list[str] = Field(min_length=1)
