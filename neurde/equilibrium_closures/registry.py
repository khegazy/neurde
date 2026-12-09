# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the equilibrium registry and the decorator that fills it.

``EQUILIBRIUM_REGISTRY`` maps a closure type name to its class. ``register_equilibrium``
adds a class and rejects a duplicate name and a class that is not a ``BaseEquilibrium``.
``list_equilibrium_types`` splits the names into learned and numeric.

The file is separate so that each implementation imports the decorator without importing
the factory. ``plugins.py`` imports the implementations when the package is imported.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.solver.base.learned import LearnedComponent

# The registered classes, by the closure type name.
EQUILIBRIUM_REGISTRY: dict[str, type[BaseEquilibrium[Any]]] = {}


def register_equilibrium[TEquilibrium: type[BaseEquilibrium[Any]]](
    name: str,
) -> Callable[[TEquilibrium], TEquilibrium]:
    """
    Return the decorator that registers an equilibrium class under a name.

    The decorator returns the class unchanged. It raises ``TypeError`` for a class that
    is not a ``BaseEquilibrium`` subclass. It raises ``ValueError`` when another class
    already holds the name.

    Args:
        name: The closure type name, the ``type`` of the closure config.

    Returns:
        The decorator.
    """

    def decorator(cls: TEquilibrium) -> TEquilibrium:
        if not issubclass(cls, BaseEquilibrium):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of equilibrium "
                f"BaseEquilibrium, got {cls.__mro__}."
            )
        existing = EQUILIBRIUM_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate equilibrium registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        EQUILIBRIUM_REGISTRY[name] = cls
        return cls

    return decorator


def list_equilibrium_types() -> tuple[list[str], list[str]]:
    """
    List the registered closure type names.

    Returns:
        Two sorted lists: the names of the learned equilibria, then the names of the
        numeric ones.
    """
    learned = [
        name
        for name, cls in EQUILIBRIUM_REGISTRY.items()
        if issubclass(cls, LearnedComponent)
    ]
    return (sorted(learned), sorted(set(EQUILIBRIUM_REGISTRY) - set(learned)))
