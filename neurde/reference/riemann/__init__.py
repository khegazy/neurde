# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exact Riemann solutions of the 1D Euler and MHD equations.

The package holds the 1D solution (`euler_1d`), the solution of an oblique, moving
problem (`euler_nd`) and the 1D solution of ideal MHD (`mhd_1d`). Case-facing overlays
live in ``simulations/<group>/reference.py`` and are sampled via
:mod:`neurde.reference.group`.
"""

from neurde.reference.riemann.euler_1d import exact_riemann

__all__ = [
    "exact_riemann",
]
