# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Per-model normalization: the units, the data and the features of a model.

The package offers :class:`Normalize`, the base of every model, and
:class:`AppliedNorms`, the record of one ``normalize_units_data`` call. It offers the base
classes and the registry of the normalization schemes, the unit conversion functions
:func:`conversion_factor` and :func:`convert_mapping`, and the errors that the
normalization raises.
"""

from neurde.normalization.normalize import (
    SOLVER_UNITS,
    AppliedNorms,
    Normalize,
    Partition,
    UntaggedPartitionError,
)
from neurde.normalization.scheme import (
    NORMALIZATION_REGISTRY,
    DataNormalizationMismatchError,
    InvertibleNormalization,
    Normalization,
    normalization_class,
    register_normalization,
)
from neurde.normalization.units_norm import (
    DimensionlessConversionError,
    UnregisteredVariableError,
    conversion_factor,
    convert_mapping,
)

__all__ = [
    "NORMALIZATION_REGISTRY",
    "SOLVER_UNITS",
    "AppliedNorms",
    "DataNormalizationMismatchError",
    "InvertibleNormalization",
    "Normalization",
    "Normalize",
    "Partition",
    "DimensionlessConversionError",
    "UnregisteredVariableError",
    "UntaggedPartitionError",
    "conversion_factor",
    "convert_mapping",
    "normalization_class",
    "register_normalization",
]
