# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The boundary faces of a domain, for the lattice and the finite-volume solver.

A case names a face by its ``type``. A plugin registers the config model of a face with
``FACE_CONFIGS``, and its behaviour with ``register_lbm_boundary`` or
``register_finite_volume_face``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.common.boundary_conditions import (
    FACE_CONFIGS,
    NESTED_FACE_CONFIGS,
    AbsorbingSponge,
    AxisFaces,
    BoundaryConditions,
    BoundaryFace,
    CharacteristicOutflowFace,
    ConvectiveOutflowFace,
    FaceBC,
    FaceSpec,
    FixedStateFace,
    FixedStripFace,
    InletFace,
    MovingMachShockFace,
    NestableFace,
    NestedSpec,
    NeumanFace,
    OutflowFace,
    PeriodicAxes,
    PressureOutletFace,
    ReflectiveFace,
    RiemannOutflowFace,
    RobinFace,
    SplitFace,
    WallFace,
)
from neurde.config.common.walls import WallConditionConfig
from neurde.io.rollout.geometry_metadata import (
    BoundaryDisplayStyle,
    RecordingGeometry,
    RecordingOverlayLayer,
)
from neurde.solver.finite_volume.boundaries.behaviour import (
    ExpandedFaceBehaviour,
    FiniteVolumeFaceBehaviour,
)
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    SolverScales,
)
from neurde.solver.finite_volume.boundaries.registry import (
    FINITE_VOLUME_FACE_REGISTRY,
    register_finite_volume_face,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.boundaries.walls import (
    FiniteVolumeBoundObstacle,
    GhostWalls,
    WallSpec,
)
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.domain_face import DomainFaceRef
from neurde.solver.lbm.boundaries.registry import (
    LBM_BOUNDARY_REGISTRY,
    register_lbm_boundary,
)

__all__ = [
    "AbsorbingSponge",
    "AxisFaces",
    "BaseBoundary",
    "BoundaryConditions",
    "BoundaryDisplayStyle",
    "BoundaryFace",
    "BoundaryState",
    "CharacteristicOutflowFace",
    "ConvectiveOutflowFace",
    "DomainFaceRef",
    "ExpandedFaceBehaviour",
    "FACE_CONFIGS",
    "FINITE_VOLUME_FACE_REGISTRY",
    "FaceBC",
    "FaceSpec",
    "FiniteVolumeBoundObstacle",
    "FiniteVolumeFaceBehaviour",
    "FixedStateFace",
    "FixedStripFace",
    "GhostContext",
    "GhostWalls",
    "InletFace",
    "LBM_BOUNDARY_REGISTRY",
    "MovingMachShockFace",
    "NESTED_FACE_CONFIGS",
    "NestableFace",
    "NestedSpec",
    "NeumanFace",
    "OutflowFace",
    "PeriodicAxes",
    "PressureOutletFace",
    "RecordingGeometry",
    "RecordingOverlayLayer",
    "ReflectiveFace",
    "RiemannOutflowFace",
    "RobinFace",
    "SolverScales",
    "SplitFace",
    "WallConditionConfig",
    "WallFace",
    "WallSpec",
    "register_finite_volume_face",
    "register_lbm_boundary",
]
