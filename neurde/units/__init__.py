# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The normalization subsystem, between the physical frame and the lattice frame.

The package maps problem specifications and fields between the physical frame (the run's
unit system) and the lattice frame (``dx = dt = rho0 = 1``). It holds pure functions and
the planning and validation around them. The design has a conceptual dimensionless frame
between the two. The code materializes only the physical frame and the lattice frame,
and ``units: lattice`` names the lattice one outright. The runtime seam is
``neurde/normalization/``, which applies the factors, and ``quantities``, which renders
the labels and the factors from one dimension table. ``neurde/units/table.py`` holds that
table for each run. This package feeds both. See ``docs/units/``.
"""

from __future__ import annotations

from .anchoring import acoustic_dt, anchor_temperature, diffusive_dt
from .conversion import ConversionFactors
from .isothermal_frame import (
    isothermal_cs2,
    isothermal_mach_matched_u_l,
)
from .optimal import (
    OptimalScalesResult,
    build_optimal_plan,
    resolve_N,
    resolve_reynolds_for_optimal,
    solve_N_for_tau,
)
from .pressure_reference import emit_pressure_reference_diagnostics
from .relaxation import time_scale_of, viscous_time_of
from .scale_report import ScaleReport
from .similarity import SimilarityParameters, reynolds_from_lattice
from .validation import (
    ISOTHERMAL_CS2_RTOL,
    CheckResult,
    NormalizationValidationError,
    ValidationReport,
    check_isothermal_cs2_consistency,
    check_isothermal_cs2_for_physics,
    check_isothermal_cs2_from_params,
    run_startup_validation,
)

__all__ = [
    "ConversionFactors",
    "ISOTHERMAL_CS2_RTOL",
    "isothermal_cs2",
    "isothermal_mach_matched_u_l",
    "ScaleReport",
    "OptimalScalesResult",
    "build_optimal_plan",
    "check_isothermal_cs2_consistency",
    "check_isothermal_cs2_for_physics",
    "check_isothermal_cs2_from_params",
    "emit_pressure_reference_diagnostics",
    "resolve_N",
    "resolve_reynolds_for_optimal",
    "solve_N_for_tau",
    "CheckResult",
    "ValidationReport",
    "NormalizationValidationError",
    "run_startup_validation",
    "SimilarityParameters",
    "reynolds_from_lattice",
    "time_scale_of",
    "viscous_time_of",
    "anchor_temperature",
    "acoustic_dt",
    "diffusive_dt",
]
