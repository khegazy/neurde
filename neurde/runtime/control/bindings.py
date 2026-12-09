# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Path helpers for runtime-control bindings.

The file splits a dotted binding path and expands a vector track sample into one dotted
key for each axis.

``targets.py`` imports ``split_path`` and ``compiled.py`` imports
``expand_vector_binding``. The file imports nothing from the control package, so the two
importers share these rules without a cycle.
"""

from __future__ import annotations

from neurde.utils.layout import SPATIAL_AXIS_NAMES, component_axis_index


def split_path(path: str) -> list[str]:
    """
    Split a dotted path into its non-empty parts.

    Args:
        path: A dotted binding path.

    Returns:
        The parts of ``path`` in order.
    """
    return [p for p in path.split(".") if p]


def expand_vector_binding(target: str, values: tuple[float, ...]) -> dict[str, float]:
    """
    Map a vector track sample onto one or more dotted targets.

    The target decides how the sample expands:

    * ``….pose.center`` and ``….pose.velocity`` expand to ``.x``, ``.y`` and, in 3D,
      ``.z``.
    * ``….pose.center.x`` and the other axis forms take that component only.
    * ``….params.low`` and ``….params.high`` expand to ``.x``, ``.y`` and, in 3D,
      ``.z``.
    * ``forcing.params.sources.<id>.position`` expands to ``.x``, ``.y`` and, in 3D,
      ``.z``.

    Args:
        target: The dotted binding target.
        values: One sample of the track, one entry for each axis.

    Returns:
        The scalar for each dotted key.

    Raises:
        ValueError: If ``values`` or ``target`` is empty, or the target takes no vector.
            Also if ``values`` is too short for an axis component or has more entries
            than the spatial axes.
    """
    if not values:
        raise ValueError(f"empty vector for binding target {target!r}")
    parts = split_path(target)
    if not parts:
        raise ValueError("empty binding target")
    last = parts[-1]
    n_axes = len(SPATIAL_AXIS_NAMES)
    if last in SPATIAL_AXIS_NAMES:
        idx = component_axis_index(last)
        if idx >= len(values):
            raise ValueError(
                f"binding {target!r} needs component {idx} but track has "
                f"length {len(values)}"
            )
        return {target: values[idx]}
    if last in ("center", "velocity") and len(parts) >= 2 and parts[-2] == "pose":
        if len(values) > n_axes:
            raise ValueError(
                f"binding {target!r}: vector length {len(values)} exceeds "
                f"{n_axes} spatial axes"
            )
        return {
            f"{target}.{SPATIAL_AXIS_NAMES[i]}": values[i] for i in range(len(values))
        }
    if last in ("low", "high") and len(parts) >= 2 and parts[-2] == "params":
        if len(values) > n_axes:
            raise ValueError(
                f"binding {target!r}: vector length {len(values)} exceeds "
                f"{n_axes} spatial axes"
            )
        return {
            f"{target}.{SPATIAL_AXIS_NAMES[i]}": values[i] for i in range(len(values))
        }
    if parts[:3] == ["forcing", "params", "sources"] and last == "position":
        if len(values) > n_axes:
            raise ValueError(
                f"binding {target!r}: vector length {len(values)} exceeds "
                f"{n_axes} spatial axes"
            )
        return {
            f"{target}.{SPATIAL_AXIS_NAMES[i]}": values[i] for i in range(len(values))
        }
    raise ValueError(
        f"vector track cannot bind to {target!r}; use "
        "obstacles.<id>.pose.center / .velocity, geometry.<id>.params.low / .high, "
        "forcing.params.sources.<id>.position (or a .x/.y/.z component)"
    )
