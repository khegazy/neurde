# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the Sod cases: a Riemann problem on a finite-volume or lattice solver.

The case states its two states in ``initial_conditions``. The loader reads the
initializers of the ``sod`` cases from this file. The file registers the shared
:func:`~neurde.initialization.riemann.paint_riemann` for the cases ``default``,
``finite_volume_3d``, ``subsonic``, ``transonic`` and ``lbm_1d``.
"""

from neurde.api.initialization import RiemannIC, initializer, paint_riemann

riemann = initializer(
    "default",
    "finite_volume_3d",
    "subsonic",
    "transonic",
    "lbm_1d",
    initial_conditions=RiemannIC,
)(paint_riemann)
