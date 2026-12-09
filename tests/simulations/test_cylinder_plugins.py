# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Per-case initial conditions of ``flow_around_objects/cylinder``: the case's own
``initialize`` on a real solver paints macroscopic fields only."""

from __future__ import annotations

from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, solver_default_dtype


def test_initial_conditions_shapes() -> None:
    run_cfg = compose_case(
        "flow_around_objects/cylinder",
        [
            "case.discretization.spatial.grid=[8,8]",
            "case.discretization.temporal.grid=10",
        ],
    )
    solver, discretization = build_solver(run_cfg)

    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields

    assert len(fields.dists) == 0
    assert set(fields.observables) == {"density", "velocity", "temperature"}
    assert fields.observables["density"].shape == (1, 1, 8, 8)
    assert fields.observables["velocity"].shape == (1, 2, 8, 8)
    assert fields.observables["temperature"].shape == (1, 1, 8, 8)
