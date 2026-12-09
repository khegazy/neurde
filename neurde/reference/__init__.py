# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Analytic and literature reference solutions.

The package holds the exact Riemann solution of the Euler equations and the isentropic
vortex. It holds the exact acoustic field of sources in a layered half-space, with a
finite-difference counterpart. It also discovers and samples the reference modules of a
group.
"""

from neurde.reference.group import (
    has_group_reference,
    load_group_field_reference,
    load_group_reference,
    sample_group_field_reference,
    sample_group_reference,
)
from neurde.reference.riemann import exact_riemann

__all__ = [
    "exact_riemann",
    "has_group_reference",
    "load_group_field_reference",
    "load_group_reference",
    "sample_group_field_reference",
    "sample_group_reference",
]
