# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define FILTER_REGISTRY and register_filter, which records each filter class by name.

A filter class registers under the ``type`` of its config, as a collision registers under
its ``(type, method)``. A filter written for one collision family lives in
``collisions/<family>/filters/`` and registers here too. It is a separate file because the
filter files import the decorator and the package entry imports the filter files.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.solver.lbm.collisions.filters.base_filter import BaseFilter

FILTER_REGISTRY: dict[str, type[BaseFilter[Any]]] = {}
"""The registered classes, by the ``type`` of their config."""


def register_filter[TFilter: type[BaseFilter[Any]]](
    name: str,
) -> Callable[[TFilter], TFilter]:
    """
    Return a decorator that registers a filter class under *name*.

    The decorator raises :class:`TypeError` if the class is not a subclass of
    :class:`BaseFilter`. It raises :class:`ValueError` if another class already holds the
    name.

    Args:
        name: The ``type`` of the filter's config.

    Returns:
        The decorator. It returns the class unchanged.
    """

    def decorator(cls: TFilter) -> TFilter:
        if not (isinstance(cls, type) and issubclass(cls, BaseFilter)):
            raise TypeError(
                f"Cannot register '{getattr(cls, '__name__', cls)}': must be a subclass "
                "of BaseFilter."
            )
        existing = FILTER_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate filter registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        FILTER_REGISTRY[name] = cls
        return cls

    return decorator


def list_filter_types() -> list[str]:
    """
    List the registered filter names.

    Returns:
        The names, sorted.
    """
    return sorted(FILTER_REGISTRY)
