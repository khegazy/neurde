# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Validate the plain dicts that name a tagged ``closure:`` or ``physics:`` config.

A ``closure:`` or ``physics:`` block is the model its ``type`` selects
(:class:`~neurde.config.variants.Variants`). The union has no ``model_validate`` of its
own, so this file holds one ``TypeAdapter`` for each union and a function that wraps it.

A plain dict reaches Neurde only at a boundary: a dataset's constructor kwargs from
Hydra, or an attrs round trip. The dataset modules of ``neurde.data`` validate there once
with these functions. Code past the boundary takes the typed model.
"""

from __future__ import annotations

from pydantic import TypeAdapter

from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.physics import PhysicsConfig

_CLOSURE_ADAPTER: TypeAdapter[ClosureConfig] = TypeAdapter(ClosureConfig)
_PHYSICS_ADAPTER: TypeAdapter[PhysicsConfig] = TypeAdapter(PhysicsConfig)


def validate_closure_config(payload: dict[str, object]) -> ClosureConfig:
    """
    Validate a plain closure entry into the closure config its ``type`` names.

    An unknown ``type`` or an invalid field raises a pydantic validation error.

    Args:
        payload: The plain ``closure:`` entry, with its ``type`` key.

    Returns:
        The closure config model that ``payload["type"]`` selects.
    """
    return _CLOSURE_ADAPTER.validate_python(payload)


def validate_physics_config(payload: dict[str, object]) -> PhysicsConfig:
    """
    Validate a plain ``physics:`` block into the config its ``type`` names.

    An unknown ``type`` or an invalid field raises a pydantic validation error.

    Args:
        payload: The plain ``physics:`` block, with its ``type`` key.

    Returns:
        The physics config model that ``payload["type"]`` selects.
    """
    return _PHYSICS_ADAPTER.validate_python(payload)
