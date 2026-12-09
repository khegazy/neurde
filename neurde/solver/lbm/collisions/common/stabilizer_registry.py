# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold STABILIZER_REGISTRY, the ``register_stabilizer`` decorator and a name listing.

Every numeric and learned stabilizer imports the decorator to register under its
name, so the file stays apart from the models. ``collisions/plugins.py`` imports the
models when the package is imported. ``collision_registry.py`` is its counterpart for
collisions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer

STABILIZER_REGISTRY: dict[str, type[BaseStabilizer[Any]]] = {}
"""The registered stabilizer classes, by the ``type`` of the stabilizer config."""


def register_stabilizer[TStabilizer: type[BaseStabilizer[Any]]](
    name: str,
) -> Callable[[TStabilizer], TStabilizer]:
    """
    Return a decorator that registers a stabilizer class under *name*.

    The decorator raises :class:`TypeError` if the class is not a subclass of
    :class:`BaseStabilizer`. It raises :class:`ValueError` if *name* is already registered to
    another class.

    Args:
        name: The registry key, which the ``type`` of a config names.

    Returns:
        The decorator. It returns the class unchanged.
    """

    def decorator(cls: TStabilizer) -> TStabilizer:
        if not issubclass(cls, BaseStabilizer):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of stabilizer "
                f"BaseStabilizer, got {cls.__mro__}."
            )
        existing = STABILIZER_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate stabilizer registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        STABILIZER_REGISTRY[name] = cls
        return cls

    return decorator


def list_stabilizer_types() -> tuple[list[str], list[str]]:
    """
    List the registered names of the stabilizers.

    Returns:
        A tuple of two sorted lists. The first holds the names of the learned models and
        the second the names of the numeric ones.
    """
    learned = [
        name
        for name, cls in STABILIZER_REGISTRY.items()
        if issubclass(cls, LearnedComponent)
    ]
    return (sorted(learned), sorted(set(STABILIZER_REGISTRY) - set(learned)))
