# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacle walls of the LBM solver.

:class:`WallManager` holds the link geometry and the momentum, thermal and magnetic
policies of the obstacles. :class:`FixedEquilibriumRegion` holds a volume at
equilibrium. The solver owns one manager.
"""

from neurde.ibm.fixed_region import (
    FixedEquilibriumRegion,
)
from neurde.solver.lbm.boundaries.walls.manager import WallManager

__all__ = [
    "WallManager",
    "FixedEquilibriumRegion",
]
