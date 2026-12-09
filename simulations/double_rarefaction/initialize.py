# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the double rarefaction cases: a Riemann problem.

The case states its two states in ``initial_conditions``. The loader reads the
initializers of the ``double_rarefaction`` cases from this file. The file registers the
shared :func:`~neurde.initialization.riemann.paint_riemann` for the cases ``default`` and
``toro_2``.
"""

from neurde.api.initialization import RiemannIC, initializer, paint_riemann

riemann = initializer("default", "toro_2", initial_conditions=RiemannIC)(paint_riemann)
