# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time schemes of a finite-volume solver: the rules that pair collision and transport.

This package offers the contract (``TimeScheme``), the ``TrapezoidScheme``, which is the
default step of the solver, and the ``StageScheme``, which solves for the stages of a tableau.
The solver imports them from this package.
"""

from neurde.solver.finite_volume.timescheme.base import TimeScheme
from neurde.solver.finite_volume.timescheme.stage import StageScheme
from neurde.solver.finite_volume.timescheme.trapezoid import TrapezoidScheme

__all__ = ["StageScheme", "TimeScheme", "TrapezoidScheme"]
