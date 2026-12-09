# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The resolved ghost specs of the domain faces of a finite-volume run.

The solver, the transport, the face pass, the ghost states and the initialization loader
all import :class:`BoundaryState`. It is separate from ``walls.py`` and ``resolution.py``,
which hold the obstacle walls and the resolution of the authored faces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from neurde.config.common.boundary_conditions import FaceSide, GhostSpec, OutflowFace
from neurde.utils.layout import SPATIAL_AXIS_NAMES


@dataclass(frozen=True, slots=True)
class BoundaryState:
    """
    The resolved ghost spec of each domain face.

    This is configuration and not state. The step reads it and never writes it. The
    solver holds it, and :func:`~neurde.initialization.loader.stage_boundary` puts it there
    once, after the initial condition. An axis with no pair is open.

    Args:
        faces: The ghost specs, ``{x: (low, high), ...}``, by axis name.
    """

    faces: dict[str, tuple[GhostSpec, GhostSpec]] = field(default_factory=dict)

    def face(self, axis: int, side: FaceSide) -> GhostSpec:
        """
        Return the resolved ghost spec of one domain face.

        Args:
            axis: The index of the spatial axis, 0 for ``x``.
            side: The side of the axis, ``low`` or ``high``.

        Returns:
            The ghost spec of the face. A face with no resolved spec is an open face.
        """
        pair = self.faces.get(SPATIAL_AXIS_NAMES[axis])
        if pair is None:
            return OutflowFace(type="outflow")
        return pair[0 if side == "low" else 1]
