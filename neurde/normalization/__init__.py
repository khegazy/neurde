# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Per-model normalization: the unit system a model computes in, and its features.

The package offers :class:`Normalize`, the base of every model, and
:class:`AppliedNorms`, the record of one ``normalize`` call. It offers the unit
conversion functions :func:`conversion_factor` and :func:`convert_mapping`, and the
errors that the normalization raises.
"""

from neurde.normalization.normalize import (
    SOLVER_UNITS,
    AppliedNorms,
    FeaturePolicyMismatchError,
    Normalize,
    Partition,
    UntaggedPartitionError,
)
from neurde.normalization.units_norm import (
    DimensionlessConversionError,
    UnregisteredVariableError,
    conversion_factor,
    convert_mapping,
)

__all__ = [
    "SOLVER_UNITS",
    "AppliedNorms",
    "FeaturePolicyMismatchError",
    "Normalize",
    "Partition",
    "DimensionlessConversionError",
    "UnregisteredVariableError",
    "UntaggedPartitionError",
    "conversion_factor",
    "convert_mapping",
]
