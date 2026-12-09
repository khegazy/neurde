# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registry of effective-viscosity closures and the decorator that fills it.

The file holds ``EFFECTIVE_VISCOSITY_REGISTRY`` and ``register_effective_viscosity``,
which a closure uses to register by name. The package factory, ``bruggeman`` and
``tau_net`` import it. It is separate from the closures because they import it.
``plugins.py`` imports the closures when the package is imported.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity import (
    EffectiveViscosity,
)

EFFECTIVE_VISCOSITY_REGISTRY: dict[str, type[EffectiveViscosity[Any]]] = {}


def register_effective_viscosity[T: type[EffectiveViscosity[Any]]](
    name: str,
) -> Callable[[T], T]:
    """
    Register an effective-viscosity closure class under *name*.

    The returned decorator raises a ``ValueError`` when a different class is already
    registered under *name*.

    Args:
        name: The registry key, the ``type`` of the configuration.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: T) -> T:
        existing = EFFECTIVE_VISCOSITY_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate effective-viscosity registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        EFFECTIVE_VISCOSITY_REGISTRY[name] = cls
        return cls

    return decorator
