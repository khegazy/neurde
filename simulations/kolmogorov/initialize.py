# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the Kolmogorov case: the doubly periodic double shear layer.

The loader reads the initializers of the ``kolmogorov`` cases from this file. It
registers the shared :func:`~neurde.initialization.shear_layer.paint_double_shear_layer`
for the case ``Re-50k_Ma-1en1``.
"""

from neurde.api.initialization import (
    DoubleShearLayerIC,
    initializer,
    paint_double_shear_layer,
)

double_shear_layer = initializer(
    "Re-50k_Ma-1en1", initial_conditions=DoubleShearLayerIC
)(paint_double_shear_layer)
