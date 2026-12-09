# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the registry of the equilibrium methods and the decorator that fills it.

``METHOD_REGISTRY`` maps a method name to its ``EquilibriumMethod`` class.
``register_equilibrium_method`` adds a class. ``get_equilibrium_method`` returns one by
name. The file registers methods and holds none.

It is separate from ``method.py`` by the convention of a base file and a registry file,
as in ``equilibrium_closures/registry.py``. Each method module imports the decorator
from here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .method import EquilibriumMethod

# The registered method classes, by method name.
METHOD_REGISTRY: dict[str, type[EquilibriumMethod[Any]]] = {}


def register_equilibrium_method[TMethod: type[EquilibriumMethod[Any]]](
    name: str,
) -> Callable[[TMethod], TMethod]:
    """
    Return the decorator that registers an equilibrium method class under a name.

    The decorator returns the class unchanged. It raises ``TypeError`` for a class that
    is not an ``EquilibriumMethod`` subclass. It raises ``ValueError`` when another
    class already holds the name.

    Args:
        name: The method name, the ``type`` of the ``method`` block of the closure
            config.

    Returns:
        The decorator.
    """

    def decorator(cls: TMethod) -> TMethod:
        if not issubclass(cls, EquilibriumMethod):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of "
                f"EquilibriumMethod, got {cls.__mro__}."
            )
        existing = METHOD_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate equilibrium method registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        METHOD_REGISTRY[name] = cls
        return cls

    return decorator


def get_equilibrium_method(name: str) -> type[EquilibriumMethod[Any]]:
    """
    Return the registered method class of a name.

    Args:
        name: The method name.

    Returns:
        The ``EquilibriumMethod`` subclass that ``LearnedEquilibrium`` builds.

    Raises:
        ValueError: If no method has that name. The message lists the registered names.
    """
    try:
        return METHOD_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(METHOD_REGISTRY))
        raise ValueError(
            f"Unknown equilibrium method {name!r}. Available methods: {available}."
        ) from exc
