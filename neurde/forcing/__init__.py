# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The mechanical forcing laws that every solver shares, and how to find them.

The package exports the ``ForcingLaw`` base class and the registry and its decorator.
``get_forcing_law`` builds the law that a physics config names. ``forcing_law_class``
finds a law class by its ``forcing_term`` type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.config.components.forcing import SumForcingTermConfig
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import (
    FORCING_REGISTRY,
    list_forcing_types,
    register_forcing,
)

if TYPE_CHECKING:
    from neurde.config.components.forcing import ForcingTermConfig
    from neurde.config.components.physics import PhysicsConfig
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


def forcing_law_class(forcing_type: str) -> type[ForcingLaw[Any]]:
    """
    Return the law class registered under a ``forcing_term`` type.

    The first call loads the built-in laws through ``ensure_package_plugins``.

    Args:
        forcing_type: The ``type`` of a ``forcing_term`` config, such as ``constant``.

    Returns:
        The registered subclass of ``ForcingLaw``.

    Raises:
        ValueError: If no law is registered under ``forcing_type``.
    """
    ensure_package_plugins(__name__)
    forcing_class = FORCING_REGISTRY.get(forcing_type)
    if forcing_class is None:
        raise ValueError(
            unknown_tag_message("forcing_term type", forcing_type, list_forcing_types())
        )
    return forcing_class


def forcing_law_types(forcing: ForcingTermConfig) -> tuple[str, ...]:
    """
    List the law types that a ``forcing_term`` config names.

    Args:
        forcing: The ``forcing_term`` config of a physics.

    Returns:
        The type of each term for a ``sum`` config, and a one-element tuple for any
        other law.
    """
    if isinstance(forcing, SumForcingTermConfig):
        return tuple(term.type for term in forcing.terms)
    return (forcing.type,)


def forcing_law_classes(
    forcing: ForcingTermConfig,
) -> tuple[type[ForcingLaw[Any]], ...]:
    """
    Return the classes of the laws that a ``forcing_term`` config names.

    A caller reads what a class states before any law is built: its channels, how it is
    applied and what it preserves.

    Args:
        forcing: The ``forcing_term`` config of a physics.

    Returns:
        The class of each type that :func:`forcing_law_types` lists, in the same order.
    """
    return tuple(forcing_law_class(name) for name in forcing_law_types(forcing))


def get_forcing_law(
    context: NeurdeContext, physics: BasePhysics[Any], physics_config: PhysicsConfig
) -> ForcingLaw[Any] | None:
    """
    Build the forcing law that a physics config names, for a run.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        physics_config: The physics config. Its ``forcing_term`` names the law.

    Returns:
        The law, or ``None`` when ``physics_config`` has no ``forcing_term``.
    """
    forcing = physics_config.forcing_term
    if forcing is None:
        return None
    return forcing_law_class(forcing.type)(context, physics, forcing)


__all__ = [
    "FORCING_REGISTRY",
    "ForcingLaw",
    "ForcingState",
    "forcing_law_classes",
    "forcing_law_class",
    "forcing_law_types",
    "get_forcing_law",
    "list_forcing_types",
    "register_forcing",
]
