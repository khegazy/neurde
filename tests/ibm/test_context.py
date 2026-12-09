# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The IBM setup context a solver hands its manager (`neurde/ibm/context.py`)."""

from __future__ import annotations

from neurde.ibm.context import IBMSetupContext
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for


def test_the_finite_volume_context_names_the_populations_and_the_energy_one() -> None:
    solver = finite_volume_solver(fresh_solver_for("ibm/cylinder_finite_volume"))

    ctx = IBMSetupContext.from_solver(solver)

    assert ctx.dist_labels == ("ft", "gt")
    assert ctx.energy_label == "gt"
