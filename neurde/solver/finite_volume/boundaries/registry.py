# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registry of finite-volume face behaviours and the decorator that fills it.

The file holds ``FINITE_VOLUME_FACE_REGISTRY`` and ``register_finite_volume_face``, which a behaviour uses
to register under the ``type`` of its face, and :func:`finite_volume_face`, which the solver uses to
look one up. The built-in behaviours and the modules that read a face import it. It is
separate from the behaviours because they import it. ``plugins.py`` imports them at the
first lookup of a tag that is not yet registered.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.config.common.boundary_conditions import FiniteVolumeBoundaryConditionError
from neurde.config.plugins import ensure_package_plugins
from neurde.solver.finite_volume.boundaries.behaviour import FiniteVolumeFaceBehaviour

FINITE_VOLUME_FACE_REGISTRY: dict[str, type[FiniteVolumeFaceBehaviour[Any]]] = {}
"""
The behaviour classes, by the ``type`` of the face.

The registry holds the built-in behaviours once :func:`finite_volume_face` has looked up a tag
that was not registered, or ``ensure_package_plugins("neurde.solver.finite_volume.boundaries")``.
"""


def register_finite_volume_face[T: type[FiniteVolumeFaceBehaviour[Any]]](
    tag: str,
) -> Callable[[T], T]:
    """
    Register the finite-volume behaviour of a face under the ``type`` of the face.

    The returned decorator raises a ``TypeError`` when the class is not a
    :class:`FiniteVolumeFaceBehaviour`, and a ``ValueError`` when a different class is already
    registered under *tag*. It accepts a second registration of the same class. The
    config model of a face that a project adds also registers with
    :data:`~neurde.config.common.boundary_conditions.FACE_CONFIGS`, so that a case can
    name it.

    Args:
        tag: The registry key, the ``type`` of the face model.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: T) -> T:
        if not (isinstance(cls, type) and issubclass(cls, FiniteVolumeFaceBehaviour)):
            raise TypeError(
                f"{getattr(cls, '__qualname__', cls)!r} cannot be the finite-volume behaviour of "
                f"the face {tag!r}: it is not a FiniteVolumeFaceBehaviour"
            )
        existing = FINITE_VOLUME_FACE_REGISTRY.get(tag)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate finite-volume face registration for '{tag}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        FINITE_VOLUME_FACE_REGISTRY[tag] = cls
        return cls

    return decorator


def finite_volume_face(tag: str) -> FiniteVolumeFaceBehaviour[Any]:
    """
    Find the finite-volume behaviour of the face type *tag*.

    A tag that is registered answers at once. Otherwise the built-in behaviours load,
    then the plugins, and the lookup tries again.

    Args:
        tag: The ``type`` of a face.

    Returns:
        The behaviour registered under *tag*.

    Raises:
        FiniteVolumeBoundaryConditionError: If no behaviour is registered under *tag*. The
            message lists the registered tags.
    """
    behaviour = FINITE_VOLUME_FACE_REGISTRY.get(tag)
    if behaviour is None:
        ensure_package_plugins("neurde.solver.finite_volume.boundaries")
        behaviour = FINITE_VOLUME_FACE_REGISTRY.get(tag)
    if behaviour is None:
        raise FiniteVolumeBoundaryConditionError(
            f"unknown finite-volume face type {tag!r}; the registered ones are "
            f"{sorted(FINITE_VOLUME_FACE_REGISTRY)}"
        )
    return behaviour()
