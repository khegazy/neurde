# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training-time augmentation of samples by the symmetries of the case.

The package offers ``GeometricAugmentation``, the transform that moves a sample by a
random symmetry, ``AllowedOperations``, the set of symmetries a case permits, and
``observable_law``.
"""

from neurde.data.augmentation.group import AllowedOperations
from neurde.data.augmentation.transform import GeometricAugmentation, observable_law

__all__ = [
    "AllowedOperations",
    "GeometricAugmentation",
    "observable_law",
]
