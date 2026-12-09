# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`BaseSolver.tracker_run_scalars`: a tracked run records how it was normalized.

The solver's scale report and startup-validation report are the run-level scalars of
a tracked run (``units/*`` conversion factors and similarity parameters, ``validation/*``
check values), numeric only so an MLflow backend accepts them.
"""

from __future__ import annotations

from tests.support.solvers import fresh_solver_for


def test_the_run_scalars_hold_the_plan_and_the_report() -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly",
    )

    scalars = solver.tracker_run_scalars()

    assert any(key.startswith("units/") for key in scalars)
    assert any(key.startswith("validation/") for key in scalars)
    assert all(isinstance(v, (int, float)) for v in scalars.values())
