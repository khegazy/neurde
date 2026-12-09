# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles of a case and the immersed-boundary operators.

An obstacle has a geometry, a pose and a motion. The immersed boundary couples it to the
flow in the lattice and the finite-volume solver.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.common.obstacles import ContinuumIBMSpec
from neurde.ibm.delta import DELTA_KERNELS, DeltaKernel, get_delta_kernel
from neurde.ibm.forcing import interpolate_at_markers, spread_from_markers
from neurde.ibm.mls import MlsStencil, build_mls_stencil
from neurde.ibm.weights import calibrate_lagrangian_weights, sprint_error
from neurde.obstacles.bound import BoundObstacle
from neurde.obstacles.case_obstacles import CaseObstacles
from neurde.obstacles.geometry import (
    Airfoil,
    BaseObstacle,
    Box,
    Cylinder,
    Mask,
    Mesh,
    PosedObstacle,
    RigidWall,
    Sphere,
)
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.obstacles.mesh_assets import load_mesh_geometry
from neurde.obstacles.naca import (
    AirfoilSection,
    CamberLine,
    FourDigitThickness,
    ModifiedFourDigitThickness,
    NoCamber,
    ThickForm,
    ThreeDigitCamber,
    TwoDigitCamber,
    parse_designation,
)
from neurde.obstacles.pose import ObstaclePose

__all__ = [
    "Airfoil",
    "AirfoilSection",
    "BaseObstacle",
    "BoundObstacle",
    "Box",
    "CamberLine",
    "CaseObstacles",
    "ContinuumIBMObstacle",
    "ContinuumIBMSpec",
    "Cylinder",
    "DELTA_KERNELS",
    "DeltaKernel",
    "FourDigitThickness",
    "Mask",
    "Mesh",
    "MlsStencil",
    "ModifiedFourDigitThickness",
    "NoCamber",
    "ObstaclePose",
    "PosedObstacle",
    "RigidWall",
    "Sphere",
    "ThickForm",
    "ThreeDigitCamber",
    "TwoDigitCamber",
    "build_mls_stencil",
    "calibrate_lagrangian_weights",
    "get_delta_kernel",
    "interpolate_at_markers",
    "load_mesh_geometry",
    "parse_designation",
    "spread_from_markers",
    "sprint_error",
]
