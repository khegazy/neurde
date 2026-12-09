# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Acoustic reference fields.

The package holds three modules. `layered` has the exact field of point sources in a
layered half-space. `sources` has the sources that drive it. `fdtd` has a second-order
finite-difference solution of the Kelvin-Voigt medium, for media that have no exact
field.
"""

from neurde.reference.acoustic.fdtd import FdtdField, fdtd, stable_substeps
from neurde.reference.acoustic.layered import (
    Emitter,
    Field,
    Interface,
    Layer,
    LayeredHalfSpace,
    Wall,
    interface_reflection,
    normal_incidence_coefficients,
    solve,
    squared_speed,
    vertical_wavenumber,
)
from neurde.reference.acoustic.sources import (
    RECORD_OFFSET,
    gaussian_monopole,
    ricker,
    ricker_integral,
    viscous_monopole,
)

__all__ = [
    "RECORD_OFFSET",
    "Emitter",
    "FdtdField",
    "Field",
    "Interface",
    "Layer",
    "LayeredHalfSpace",
    "Wall",
    "fdtd",
    "gaussian_monopole",
    "interface_reflection",
    "normal_incidence_coefficients",
    "ricker",
    "ricker_integral",
    "solve",
    "squared_speed",
    "stable_substeps",
    "vertical_wavenumber",
    "viscous_monopole",
]
