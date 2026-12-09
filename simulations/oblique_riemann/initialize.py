# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the oblique cases: a Riemann problem across a slanted interface.

The case states its two states in ``initial_conditions``. The loader reads the
initializers of the ``oblique_riemann`` cases from this file. The file registers the
shared :func:`~neurde.initialization.riemann.paint_riemann` for the cases ``default``,
``boosted``, ``strong_shock`` and ``diagonal_3d``. The interface is oblique to the mesh.
"""

from neurde.api.initialization import RiemannIC, initializer, paint_riemann

riemann = initializer(
    "default", "boosted", "strong_shock", "diagonal_3d", initial_conditions=RiemannIC
)(paint_riemann)
