# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold COLLISION_REGISTRY and the ``register_collision`` decorator.

A collision registers its class under the pair ``(type, method)`` of its config with the
decorator, as its config registers with ``COLLISION_CONFIGS``. The file is separate from
the collision files because they import it. ``collisions/plugins.py`` imports the
families when the package is imported.

Until the stabilizers become collisions, the registry also holds the stabilizer classes,
under the pairs of the realizations they become, and the learned collision of Corbetta.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
from neurde.solver.lbm.collisions.learned.collision import LearnedCollision

type Registered = BaseCollision[Any] | BaseStabilizer[Any] | LearnedCollision
"""What the registry holds: a collision, a stabilizer or the learned collision."""

COLLISION_REGISTRY: dict[tuple[str, str | None], type[Registered]] = {}
"""The registered classes, by the ``(type, method)`` of their config."""


def register_collision[TCollision: type[Registered]](
    type: str,
    *,
    method: str | None = None,
) -> Callable[[TCollision], TCollision]:
    """
    Return a decorator that registers a collision class under ``(type, method)``.

    The decorator raises :class:`TypeError` if the class is not a subclass of
    :class:`BaseCollision`, :class:`BaseStabilizer` or :class:`LearnedCollision`. It
    raises :class:`ValueError` if the pair is already registered to another class.

    Args:
        type: The collision family, which the ``type`` of a config names.
        method: The realization, which the ``method`` of a config names. ``None`` for a
            collision that has one (BGK, MRT).

    Returns:
        The decorator. It returns the class unchanged.
    """
    key = (type, method)

    def decorator(cls: TCollision) -> TCollision:
        if not issubclass(cls, (BaseCollision, BaseStabilizer, LearnedCollision)):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of BaseCollision, "
                f"got {cls.__mro__}."
            )
        existing = COLLISION_REGISTRY.get(key)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate collision registration for {key}: "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        COLLISION_REGISTRY[key] = cls
        return cls

    return decorator


def list_collision_types() -> list[tuple[str, str | None]]:
    """
    List the registered ``(type, method)`` pairs.

    Returns:
        The pairs, sorted, with a missing method ordered first.
    """
    return sorted(COLLISION_REGISTRY, key=lambda key: (key[0], key[1] or ""))
