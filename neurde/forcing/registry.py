# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the registry of forcing laws and the decorator that fills it.

The module holds ``FORCING_REGISTRY``, the ``register_forcing`` decorator that rejects a
duplicate name, and ``list_forcing_types``. Every law module imports it. It is apart
from ``plugins.py`` so that a law registers without importing the other laws. The
laws register at the first lookup, not at import: ``neurde.forcing`` cannot import them
as it is imported, because the config layer imports a module of the package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.forcing.law import ForcingLaw

FORCING_REGISTRY: dict[str, type[ForcingLaw[Any]]] = {}
"""
The law classes, by ``forcing_term`` type.

The registry holds the built-in laws once ``forcing_law_class`` has run, or
``ensure_package_plugins("neurde.forcing")``, and not before.
"""


def register_forcing[L: ForcingLaw[Any]](name: str) -> Callable[[type[L]], type[L]]:
    """
    Return a decorator that registers a :class:`ForcingLaw` subclass under a name.

    The decorator accepts a second registration of the same class. It raises
    ``ValueError`` when the name belongs to another class. It returns the class
    unchanged.

    Args:
        name: The ``type`` that a ``forcing_term`` config uses to select the law.

    Returns:
        The decorator.
    """

    def decorator(cls: type[L]) -> type[L]:
        existing = FORCING_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Forcing name {name!r} is already registered to "
                f"{existing.__module__}.{existing.__qualname__}; cannot register "
                f"{cls.__module__}.{cls.__qualname__}."
            )
        FORCING_REGISTRY[name] = cls
        return cls

    return decorator


def list_forcing_types() -> list[str]:
    """
    List the registered ``forcing_term`` type names in sorted order.

    Returns:
        The names.
    """
    return sorted(FORCING_REGISTRY)


__all__ = ["FORCING_REGISTRY", "list_forcing_types", "register_forcing"]
