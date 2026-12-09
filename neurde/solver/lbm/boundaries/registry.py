# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registry of LBM boundary classes and the decorator that fills it.

The file holds ``LBM_BOUNDARY_REGISTRY`` and ``register_lbm_boundary``, which a boundary
class uses to register under the ``type`` of its face. The face composer and the
classes of ``domain/`` import it. It is separate from the classes so that registering
does not import any of them.
"""

from __future__ import annotations

from collections.abc import Callable

from neurde.solver.lbm.boundaries.base import BaseBoundary

LBM_BOUNDARY_REGISTRY: dict[str, type[BaseBoundary]] = {}


def register_lbm_boundary[T: type[BaseBoundary]](name: str) -> Callable[[T], T]:
    """
    Register an LBM boundary class under the ``type`` of the face that builds it.

    The returned decorator raises a ``ValueError`` when a different class is already
    registered under *name*.

    Args:
        name: The registry key, the ``type`` of the face model in
            :data:`~neurde.config.common.boundary_conditions.FACE_CONFIGS`.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: T) -> T:
        existing = LBM_BOUNDARY_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate LBM boundary registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        LBM_BOUNDARY_REGISTRY[name] = cls
        return cls

    return decorator
