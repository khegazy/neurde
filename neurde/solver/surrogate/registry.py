# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the registry of the surrogate model classes and its lookup.

The file defines ``SURROGATE_MODEL_REGISTRY``, the ``register_surrogate_model``
decorator and ``get_surrogate_model_class``, which loads the plugins that are not
Neurde's on first use. The built-in models register when the package is imported. The
file is separate from ``solver.py`` because the models import the decorator and the
solver imports the lookup. Each of them would import the other if they shared a file.
"""

from __future__ import annotations

from collections.abc import Callable

from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.solver.surrogate.solver import SurrogateSolver

SURROGATE_MODEL_REGISTRY: dict[str, type[SurrogateSolver]] = {}
"""The surrogate model classes, by the ``type`` of the model config."""


def register_surrogate_model[TSurrogateModel: SurrogateSolver](
    name: str,
) -> Callable[[type[TSurrogateModel]], type[TSurrogateModel]]:
    """
    Register a surrogate model class under a name with a class decorator.

    A different class under a registered name raises ``ValueError`` when the decorator
    runs. Registering the same class again does nothing. The decorator does not set
    ``name`` on the class, as :func:`~neurde.solver.registry.register_solver` does. A
    model is a ``SurrogateSolver``, which ``@register_solver("surrogate")`` names, and
    ``name`` is the solver family that a rollout file records (``neurde_solver``). A
    model keeps ``surrogate``.

    Args:
        name: The registry key. ``solver.model.type`` of a case names it.

    Returns:
        The class decorator. It returns the class it registers.
    """

    def decorator(cls: type[TSurrogateModel]) -> type[TSurrogateModel]:
        existing = SURROGATE_MODEL_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate surrogate model '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        SURROGATE_MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_surrogate_model_class(name: str) -> type[SurrogateSolver]:
    """
    Return the surrogate model class registered under a name.

    The built-in models are registered when the package is imported. The first call
    loads the plugins that are not Neurde's.

    Args:
        name: The registry key, the ``type`` of the model config.

    Returns:
        The registered class.

    Raises:
        ValueError: If no class is registered under *name*.
    """
    ensure_package_plugins("neurde.solver.surrogate")
    try:
        return SURROGATE_MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            unknown_tag_message("surrogate model", name, SURROGATE_MODEL_REGISTRY)
        ) from exc


__all__ = [
    "SURROGATE_MODEL_REGISTRY",
    "get_surrogate_model_class",
    "register_surrogate_model",
]
