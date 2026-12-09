# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Outer-domain face conditions of the LBM solver.

The package offers one class for each face type that a case names in its
``boundary_conditions``: ``Inlet``, ``Neuman``, ``Wall``, ``PressureOutlet``,
``RiemannOutflow``, ``ConvectiveOutflow``, ``CharacteristicOutflow`` and ``Robin``. Each
registers with ``register_lbm_boundary`` under the ``type`` of its face, and the face
composer looks the class up by that type.
"""

from neurde.solver.lbm.boundaries.domain.characteristic_outflow import (
    CharacteristicOutflow,
)
from neurde.solver.lbm.boundaries.domain.convective_outflow import (
    ConvectiveOutflow,
)
from neurde.solver.lbm.boundaries.domain.inlet import Inlet
from neurde.solver.lbm.boundaries.domain.neuman import Neuman
from neurde.solver.lbm.boundaries.domain.pressure_outlet import PressureOutlet
from neurde.solver.lbm.boundaries.domain.riemann_outflow import RiemannOutflow
from neurde.solver.lbm.boundaries.domain.robin import Robin
from neurde.solver.lbm.boundaries.domain.wall import Wall

__all__ = [
    "CharacteristicOutflow",
    "ConvectiveOutflow",
    "Inlet",
    "Neuman",
    "PressureOutlet",
    "RiemannOutflow",
    "Robin",
    "Wall",
]
