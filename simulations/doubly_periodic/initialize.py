# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the doubly periodic cases: the double shear layer.

The group has one case, the double shear layer. The case config and the overrides of the
run give the Reynolds number, the grid and the knobs of the shear and the perturbation.

The loader reads the initializers of the ``doubly_periodic`` cases from this file. It
registers the shared :func:`~neurde.initialization.shear_layer.paint_double_shear_layer`
for the case ``shear_layer``.
"""

from neurde.api.initialization import (
    DoubleShearLayerIC,
    initializer,
    paint_double_shear_layer,
)

double_shear_layer = initializer(
    "shear_layer",
    initial_conditions=DoubleShearLayerIC,
)(paint_double_shear_layer)
