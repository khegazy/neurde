# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The discrete velocity sets of Neurde and the lattice that holds one on a device.

`velocity_set` names a set in plain numbers, and `Lattice` puts one on the precision and
the device of a run. `get_velocity_set` and `get_lattice` build them from a
`LatticeConfig`. `require_lattice` checks what a physics needs of a lattice. The index
tables, the isometries and the quadrature polish live in their own modules.
"""

from neurde.lattice.lattice import (
    Lattice,
    get_lattice,
    get_velocity_set,
    require_lattice,
)
from neurde.lattice.velocity_set import VelocitySet, velocity_set

__all__ = [
    "Lattice",
    "VelocitySet",
    "get_lattice",
    "get_velocity_set",
    "require_lattice",
    "velocity_set",
]
