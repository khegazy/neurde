# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Short CPU rollouts on representative IBM / link-wall cases.

Exercises Hydra compose, obstacles vs obstacles, continuum IBM,
face-first BCs, and ``run_initialize`` → ``solver.forward`` on a tiny grid.
"""

from __future__ import annotations

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, solver_default_dtype


@pytest.mark.parametrize(
    ("case", "extra_overrides"),
    [
        (
            "flow_around_objects/cylinder",
            [
                "case.discretization.spatial.grid=[32,32]",
                "case.discretization.temporal.grid=8",
            ],
        ),
        (
            "ibm/cylinder_stationary",
            [
                "case.discretization.spatial.grid=[48,32]",
                "case.discretization.temporal.grid=8",
                "case.obstacles.0.center={cell:[12,16]}",
                "case.obstacles.0.radius=4",
            ],
        ),
        (
            "ibm/cylinder_link_wall",
            [
                "case.discretization.spatial.grid=[48,32]",
                "case.discretization.temporal.grid=8",
                "case.obstacles.0.center={cell:[12,16]}",
                "case.obstacles.0.radius=4",
            ],
        ),
        (
            "ibm/thermal_conduction",
            [
                "case.discretization.spatial.grid=[24,64]",
                "case.discretization.temporal.grid=8",
                "case.obstacles.0.low=[0,16]",
                "case.obstacles.0.high=[23,16]",
                "case.obstacles.1.low=[0,47]",
                "case.obstacles.1.high=[23,47]",
            ],
        ),
    ],
)
def test_case_short_rollout_cpu(case: str, extra_overrides: list[str]) -> None:
    run_cfg = compose_case(
        case, ["runtime_logging.every_n=0", "io.save_results=false", *extra_overrides]
    )
    solver, discretization = build_solver(run_cfg)
    grid = tuple(present(discretization.spatial.grid))

    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields
        with torch.no_grad():
            solver(fields, pred_length=8, save_results=False, record_forecast=False)

    density = fields.observables["density"]
    velocity = fields.observables["velocity"]
    assert solver.rollout_stats.stop_reason == "completed"
    assert density.shape == (1, 1, *grid)
    assert velocity.shape[1] == len(grid)
    assert bool(torch.isfinite(density).all())
    assert bool(torch.isfinite(velocity).all())
    assert float(density.abs().max()) < 50.0
