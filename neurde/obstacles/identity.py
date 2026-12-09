# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What one obstacle is called, asked the same way at build and at run time.

The solvers, the IBM manager and the runtime control all import this module. An
obstacle's outputs are named after the obstacle. They are where it is, how fast it moves
and how big a driven track has made it. The manager that publishes them declares them
from the obstacles it holds and writes them from the same live geometry. The declaration
and the producer take the id from one function (:func:`obstacle_id_of`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from neurde.units.dimension import LENGTH, VELOCITY, UnitDimension

if TYPE_CHECKING:
    from neurde.obstacles.geometry import BaseObstacle

CENTER_SUFFIX = "center"
"""The suffix of the output that records an obstacle's center."""

VELOCITY_SUFFIX = "velocity"
"""The suffix of the output that records an obstacle's wall velocity."""

RADIUS_SUFFIX = "radius"
"""The suffix of the output that records a driven radius."""

MARKERS_SUFFIX = "markers"
"""The suffix of the output that records the marker positions."""


def obstacle_output_key(obstacle_id: str, suffix: str) -> str:
    """
    Name one output of an obstacle for recording.

    Args:
        obstacle_id: The id of the obstacle, from `obstacle_id_of`.
        suffix: The kind of output, one of the ``*_SUFFIX`` constants.

    Returns:
        The recorded name, ``<obstacle_id>_<suffix>``.
    """
    return f"{obstacle_id}_{suffix}"


def obstacle_id_of(geometry: BaseObstacle, index: int) -> str:
    """
    Return the id of a live geometry.

    The id is what the geometry was given: its ``control_id``, else its ``name``. A
    geometry with neither is known by its index. The order is the one that
    `WallManager.resolve_geometry_id` accepts, so a case that can drive an obstacle by
    name records it under that name.

    Args:
        geometry: The live geometry.
        index: The position of the geometry among the obstacles of the case.

    Returns:
        The id as a string.
    """
    declared = geometry.control_id or geometry.name
    return declared if declared is not None else str(index)


def obstacle_dimensions(ids: Sequence[str]) -> dict[str, UnitDimension]:
    """
    Map each obstacle output to its unit dimension.

    A recorded pose then converts like any other output. A center is a length, a
    velocity is a velocity, a driven radius is a length, and a marker position is a
    length. The names belong to the case, so this module names their dimension and the
    core table does not.

    Args:
        ids: The ids of the obstacles.

    Returns:
        The unit dimension of each recorded output name.
    """
    out: dict[str, UnitDimension] = {}
    for obstacle_id in ids:
        out[obstacle_output_key(obstacle_id, CENTER_SUFFIX)] = LENGTH
        out[obstacle_output_key(obstacle_id, VELOCITY_SUFFIX)] = VELOCITY
        out[obstacle_output_key(obstacle_id, RADIUS_SUFFIX)] = LENGTH
        out[obstacle_output_key(obstacle_id, MARKERS_SUFFIX)] = LENGTH
    return out


__all__ = [
    "CENTER_SUFFIX",
    "MARKERS_SUFFIX",
    "RADIUS_SUFFIX",
    "VELOCITY_SUFFIX",
    "obstacle_dimensions",
    "obstacle_id_of",
    "obstacle_output_key",
]
