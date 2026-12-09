# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shared construction layer for tests (tests/README.md rule 2).

Import from the module that owns a helper; the names below are the entry points most
tests need.
"""

from tests.support.assertions import ATOL, RTOL, assert_close
from tests.support.cases import (
    MINIMAL_DRIVEN_CASES,
    MINIMAL_FINITE_VOLUME_CASE,
    MINIMAL_LBM_CASES,
    UNIT_VARIANTS,
    compose_case,
)
from tests.support.contexts import case_context, grid_context, physics_test_context
from tests.support.solvers import (
    build_finite_volume,
    build_solver,
    fresh_solver_for,
    solver_for,
    solver_units,
)
