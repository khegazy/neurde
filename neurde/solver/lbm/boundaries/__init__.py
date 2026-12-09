# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Boundary conditions of the LBM solver: domain faces and obstacle walls.

A case reaches the solver through two construction paths. Face-first YAML
``boundary_conditions`` go to
:func:`~neurde.solver.lbm.boundaries.face_compose.build_domain_boundaries`. It returns a
:class:`~neurde.solver.lbm.boundaries.wrapper.BoundaryWrapper` of primary
:class:`~neurde.solver.lbm.boundaries.base.BaseBoundary` instances and an optional
:class:`~neurde.solver.lbm.boundaries.modifiers.FaceAbsorbingSponge`. Case ``obstacles``
go to :func:`~neurde.obstacles.loader.load_case_obstacles`. It returns a list of
geometries, and the solver owns that list through a
:class:`~neurde.solver.lbm.boundaries.walls.manager.WallManager`.

``docs/lattice-boltzmann/boundary-conditions.qmd`` gives the user-facing overview.
"""

from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.domain import (
    CharacteristicOutflow,
    ConvectiveOutflow,
    Inlet,
    Neuman,
    PressureOutlet,
    RiemannOutflow,
    Robin,
    Wall,
)
from neurde.solver.lbm.boundaries.face_compose import (
    build_domain_boundaries,
)
from neurde.solver.lbm.boundaries.modifiers import FaceAbsorbingSponge
from neurde.solver.lbm.boundaries.walls import (
    FixedEquilibriumRegion,
    WallManager,
)
from neurde.solver.lbm.boundaries.wrapper import BoundaryWrapper

__all__ = [
    "BaseBoundary",
    "WallManager",
    "BoundaryWrapper",
    "CharacteristicOutflow",
    "ConvectiveOutflow",
    "FaceAbsorbingSponge",
    "FixedEquilibriumRegion",
    "Inlet",
    "Neuman",
    "PressureOutlet",
    "RiemannOutflow",
    "Robin",
    "Wall",
    "build_domain_boundaries",
]
