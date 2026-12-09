# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric terms of a loss or an eval, as one ``Metrics`` class.

The package re-exports ``Metrics``, which inherits the kernels of the families in
``pointwise``, ``spectral``, ``thermodynamic`` and ``stabilizer``.
"""

from neurde.evaluation.metrics.terms import Metrics

__all__ = ["Metrics"]
