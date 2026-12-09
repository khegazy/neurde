# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold COLLISION_REGISTRY and the ``register_collision`` decorator.

A collision family registers its :class:`BaseCollision` subclass by name with the
decorator. The file is separate from the collision files because they import it.
``collisions/plugins.py`` imports the families when the package is imported.
``stabilizer_registry.py`` is its counterpart for stabilizers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.solver.lbm.collisions.common.base_collision import BaseCollision

COLLISION_REGISTRY: dict[str, type[BaseCollision[Any]]] = {}
"""The registered collision classes, by the ``type`` of the collision config."""


def register_collision[TCollision: type[BaseCollision[Any]]](
    name: str,
) -> Callable[[TCollision], TCollision]:
    """
    Return a decorator that registers a collision class under *name*.

    The decorator raises :class:`TypeError` if the class is not a subclass of
    :class:`BaseCollision`. It raises :class:`ValueError` if *name* is already registered to
    another class.

    Args:
        name: The registry key, which the ``type`` of a config names.

    Returns:
        The decorator. It returns the class unchanged.
    """

    def decorator(cls: TCollision) -> TCollision:
        if not issubclass(cls, BaseCollision):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of BaseCollision, "
                f"got {cls.__mro__}."
            )
        existing = COLLISION_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate collision registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        COLLISION_REGISTRY[name] = cls
        return cls

    return decorator


def list_collision_types() -> list[str]:
    """
    List the registered collision names.

    Returns:
        The names, sorted.
    """
    return sorted(COLLISION_REGISTRY.keys())
