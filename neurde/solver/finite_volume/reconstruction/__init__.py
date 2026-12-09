# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The spatial reconstruction of the profile of a cell from the averages around it.

The schemes are limited slopes, the K3 parabola, TENO and MP. The finite-volume transports share
them. The package exports :class:`Profile`, :class:`Reconstruction`, the table
``RECONSTRUCTIONS``, :func:`build_reconstruction` and :func:`register_reconstruction`,
which a project calls to add a scheme.
"""

from neurde.solver.finite_volume.reconstruction.profile import Profile
from neurde.solver.finite_volume.reconstruction.schemes import (
    RECONSTRUCTIONS,
    Reconstruction,
    build_reconstruction,
    register_reconstruction,
)

__all__ = [
    "RECONSTRUCTIONS",
    "Profile",
    "Reconstruction",
    "build_reconstruction",
    "register_reconstruction",
]
