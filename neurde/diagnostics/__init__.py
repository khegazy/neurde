# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Diagnostics that an eval names by string, run over saved forecast snapshots.

The package re-exports the four names of ``neurde.diagnostics.diagnostics``. The
solver-independent numerics they call are in ``neurde.diagnostics.periodic``.
"""

from neurde.diagnostics.diagnostics import (
    DIAGNOSTIC_NAMES,
    compute_for_forecast,
    compute_for_snapshot,
    validate_diagnostic_names,
)

__all__ = [
    "DIAGNOSTIC_NAMES",
    "compute_for_forecast",
    "compute_for_snapshot",
    "validate_diagnostic_names",
]
