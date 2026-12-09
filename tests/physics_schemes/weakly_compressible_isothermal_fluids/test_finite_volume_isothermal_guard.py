# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The isothermal-consistency guard runs on the finite-volume step as on the lattice.

The fixed-gauge equilibrium of the finite-volume step has the variance of the lattice,
so the isothermal equation of state must give the same sound speed. The lattice states
the guard at startup. The finite-volume step states it in ``rollout_checks``, which the
solver reports once for each status.
"""

from __future__ import annotations

import torch
from neurde.initialization.state import initial_state
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

ROW = "isothermal_consistency"


def test_a_finite_volume_run_of_an_isothermal_fluid_states_the_guard_and_passes() -> (
    None
):
    run_cfg = compose_case("testing/finite_volume_weakly_compressible_2d")
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.seed_populations_from_observables(
            initial_state(
                solver,
                run_cfg,
                lambda x, y: {
                    "density": torch.ones(len(x), len(y)),
                    "velocity": torch.zeros(len(x), len(y), 2),
                },
            )
        )

        stepped = solver(fields, pred_length=1, save_results=False)

    rows = {check.name: check for check in solver.physics.rollout_checks(stepped)}

    assert rows[ROW].status == "PASS"
