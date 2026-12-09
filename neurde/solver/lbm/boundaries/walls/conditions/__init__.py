# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The wall condition policies of an obstacle: momentum, thermal and fixed equilibrium.

:class:`StationaryNoSlip` and :class:`FreeSlip` are the momentum policies.
:class:`IsothermalWall`, :class:`AdiabaticWall` and :class:`RobinWall` are the thermal
policies. :class:`FixedEquilibriumRegion` resets a volume to equilibrium. The magnetic
wall lives in its own module, which the manager imports directly.
"""

from neurde.ibm.fixed_region import (
    FixedEquilibriumRegion,
)
from neurde.solver.lbm.boundaries.walls.conditions.free_slip import (
    FreeSlip,
)
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    AdiabaticWall,
    IsothermalWall,
    RobinWall,
)

__all__ = [
    "AdiabaticWall",
    "FixedEquilibriumRegion",
    "FreeSlip",
    "IsothermalWall",
    "RobinWall",
    "StationaryNoSlip",
]
