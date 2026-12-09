# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytic references that a run is checked against.

The module holds the exact acoustic field of a layered half-space, the exact Riemann
solution of an ideal gas, Shu's isentropic vortex, the waves of ideal MHD in a periodic
box and the exact Riemann solution of ideal MHD.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.reference.acoustic import (
    Emitter,
    Interface,
    Layer,
    LayeredHalfSpace,
    fdtd,
    solve,
)
from neurde.reference.acoustic.fdtd import FdtdField, stable_substeps
from neurde.reference.acoustic.layered import Field, Wall, normal_incidence_coefficients
from neurde.reference.acoustic.sources import (
    gaussian_monopole,
    ricker,
    viscous_monopole,
)
from neurde.reference.mhd_waves import MhdWave, mhd_wave_speeds
from neurde.reference.riemann.euler_1d import (
    IdealGasState,
    exact_riemann,
    star_pressure,
)
from neurde.reference.riemann.euler_nd import exact_riemann_field
from neurde.reference.riemann.mhd_1d import MhdRiemannError, MhdState, exact_mhd_riemann
from neurde.reference.vortex import isentropic_vortex

__all__ = [
    "Emitter",
    "FdtdField",
    "Field",
    "IdealGasState",
    "Interface",
    "Layer",
    "LayeredHalfSpace",
    "MhdRiemannError",
    "MhdState",
    "MhdWave",
    "Wall",
    "exact_mhd_riemann",
    "exact_riemann",
    "exact_riemann_field",
    "fdtd",
    "gaussian_monopole",
    "isentropic_vortex",
    "mhd_wave_speeds",
    "normal_incidence_coefficients",
    "ricker",
    "solve",
    "stable_substeps",
    "star_pressure",
    "viscous_monopole",
]
