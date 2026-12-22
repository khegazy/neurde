# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define CollisionConfigBase, NumericCollision, COLLISION_CONFIGS and CollisionConfig.

A collision block is ``{type, method, <the method's fields>}``. ``type`` names the
collision family and ``method`` the way its missing piece is computed, such as the Newton
solve of the entropic scale. BGK and MRT have no method. Each config class registers with
``COLLISION_CONFIGS`` under its pair ``(type, method)``, so a pair that no class has is
refused, and a key that the class does not read is refused. A plugin adds a collision by
registering its config there, beside its class.

The collision classes in ``neurde.solver.lbm.collisions``, ``case_models`` and the model
file import the schema. It sits in the config layer, below the solver.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, SerializeAsAny

from neurde.config.variants import Variants


class CollisionConfigBase(BaseModel):
    """The fields that every collision config has: the pair of tags that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which collision: the family of the class that reads the block."""
    method: str | None = None
    """
    How the collision computes what it needs, such as its scale. ``None`` for a
    collision that has one way only (BGK, MRT).
    """


class NumericCollision:
    """
    Marks a collision config that a case may state.

    A numeric collision has no learned parameters, so it describes a simulation. A
    learned one is a model's (``model.collision``). A config joins the case's block by
    extending the marker.
    """


COLLISION_CONFIGS = Variants("collision", CollisionConfigBase, tags=("type", "method"))
"""The models of a ``collision:`` block by ``(type, method)``: a collision registers its own."""


CollisionConfig = Annotated[
    SerializeAsAny[CollisionConfigBase],
    BeforeValidator(COLLISION_CONFIGS.validate),
]
"""
A ``collision:`` block of any kind, numeric or learned.

The collision is the model that its ``(type, method)`` selects among
:data:`COLLISION_CONFIGS`, which the built-in collisions fill and a plugin adds to.
"""
