# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registry of shock-viscosity sensors and the decorator that fills it.

The file holds ``SHOCK_VISCOSITY_REGISTRY`` and ``register_shock_viscosity``,
which a sensor uses to register by name. It is separate from the sensors because they
import it. ``plugins.py`` imports the sensors when the package is imported.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.subgrid.base_shock_viscosity import ShockViscositySensor

SHOCK_VISCOSITY_REGISTRY: dict[str, type[ShockViscositySensor[Any]]] = {}
"""The sensor classes, by the ``type`` of the shock-viscosity config."""


def register_shock_viscosity[T: type[ShockViscositySensor[Any]]](
    name: str,
) -> Callable[[T], T]:
    """
    Register a shock-viscosity sensor class under *name*.

    The returned decorator raises a ``ValueError`` when a different class is already
    registered under *name*. Registering the same class again does nothing.

    Args:
        name: The registry key, the ``type`` of the configuration.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: T) -> T:
        existing = SHOCK_VISCOSITY_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate shock-viscosity registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        SHOCK_VISCOSITY_REGISTRY[name] = cls
        return cls

    return decorator
