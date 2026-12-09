# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The grid-native continuum immersed-boundary method (IBM) in the style of Peskin.

The package exports the setup context, the regularized delta kernels, the direct-forcing
helpers and ``ContinuumIBMManager``. The manager places markers on the obstacle
surfaces, interpolates the fluid state to them and spreads their forces back to the
grid.
"""

from neurde.ibm.context import IBMSetupContext
from neurde.ibm.delta import (
    COSINE_1_5,
    DELTA_KERNELS,
    PESKIN_3,
    PESKIN_4,
    PESKIN_6,
    YANG_COSINE,
    YANG_PESKIN_3,
    YANG_PESKIN_4,
    DeltaKernel,
    get_delta_kernel,
)
from neurde.ibm.forcing import (
    multi_direct_surface_force,
    resolve_acceleration,
)
from neurde.ibm.manager import ContinuumIBMManager

__all__ = [
    "IBMSetupContext",
    "COSINE_1_5",
    "DELTA_KERNELS",
    "PESKIN_3",
    "PESKIN_4",
    "PESKIN_6",
    "YANG_COSINE",
    "YANG_PESKIN_3",
    "YANG_PESKIN_4",
    "ContinuumIBMManager",
    "DeltaKernel",
    "get_delta_kernel",
    "multi_direct_surface_force",
    "resolve_acceleration",
]
