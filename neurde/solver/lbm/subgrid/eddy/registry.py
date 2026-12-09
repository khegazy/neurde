# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registry of eddy closures and the decorator that fills it.

The file holds ``EDDY_CLOSURE_REGISTRY`` and ``register_eddy_closure``, which an eddy
closure uses to register by name. The package factory, ``dynamic``, ``gradient`` and
``smagorinsky`` import it. It is separate from the closures because they import it.
``plugins.py`` imports the closures when the package is imported.
"""

from __future__ import annotations

from collections.abc import Callable

from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure

EDDY_CLOSURE_REGISTRY: dict[str, type[BaseEddyClosure]] = {}


def register_eddy_closure[TEddyClosure: type[BaseEddyClosure]](
    name: str,
) -> Callable[[TEddyClosure], TEddyClosure]:
    """
    Register an eddy closure class under *name*.

    The returned decorator raises a ``TypeError`` when the class is not a
    :class:`BaseEddyClosure`, and a ``ValueError`` when a different class is already
    registered under *name*. It accepts a second registration of the same class. A case
    names the closure by *name* as the ``type`` of ``case.subgrid.eddy``.

    Args:
        name: The registry key, the ``type`` of the configuration.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: TEddyClosure) -> TEddyClosure:
        if not issubclass(cls, BaseEddyClosure):
            raise TypeError(
                f"{cls.__qualname__} cannot be the eddy closure {name!r}: it is not "
                "a BaseEddyClosure"
            )
        existing = EDDY_CLOSURE_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate eddy closure registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        EDDY_CLOSURE_REGISTRY[name] = cls
        return cls

    return decorator
