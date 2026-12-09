# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`finite_volume.vacuum_density` through the solver: the collision it builds and what a run of a
double rarefaction does with it.

The relaxation itself is pinned in `test_collision.py`;
the measurements the setting rests on are in
`docs/notes/plans/collisionless_vacuum_and_multiscale_kinetics.md`.
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.finite_volume.collision.collision import Vacuum
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
)

RAREFACTION = "double_rarefaction/default"
SMALL = "case.discretization.spatial.grid=[64]"
VACUUM = "case.solver.vacuum_density=1.0e-2"
NONE = "case.solver.vacuum_density=null"


def test_a_run_that_states_no_vacuum_density_has_no_vacuum() -> None:
    assert (
        finite_volume_solver(
            fresh_solver_for("testing/finite_volume_2d_uniform")
        ).collision.vacuum
        is None
    )
    assert (
        finite_volume_solver(
            fresh_solver_for(RAREFACTION, SMALL, NONE)
        ).collision.vacuum
        is None
    )


def test_the_double_rarefaction_ships_with_a_vacuum_density_of_1e_4() -> None:
    solver = finite_volume_solver(fresh_solver_for(RAREFACTION, SMALL))

    assert solver.collision.vacuum == Vacuum(1.0e-4, 1.0 / 64.0)


def test_the_vacuum_is_the_density_and_the_smallest_spacing_of_the_grid() -> None:
    solver = finite_volume_solver(fresh_solver_for(RAREFACTION, SMALL, VACUUM))

    assert solver.collision.vacuum == Vacuum(1.0e-2, 1.0 / 64.0)


def test_the_vacuum_of_a_two_dimensional_grid_has_its_spacing() -> None:
    solver = finite_volume_solver(
        fresh_solver_for(
            "testing/finite_volume_2d_uniform", "case.solver.vacuum_density=1.0e-4"
        )
    )

    assert solver.collision.vacuum == Vacuum(1.0e-4, 1.0 / 16.0)


@pytest.mark.slow
def test_a_vacuum_lets_a_double_rarefaction_take_longer_steps() -> None:
    """Both runs take 300 accepted steps from the case's own initial state: the cells
    the rarefaction empties heat and cut the step (the clock reached by 300 steps is
    0.30 without the setting), and with it the steps are no longer cut (0.38)."""
    clocks = {}
    for label, extra in (("none", NONE), ("vacuum", VACUUM)):
        run_cfg = compose_case(RAREFACTION, (SMALL, extra))
        solver, discretization = build_solver(run_cfg)
        _, observables = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=300
        )
        assert bool(torch.isfinite(observables["density"]).all())
        clocks[label] = float(observables["time"].flatten()[-1])

    assert clocks["vacuum"] > 1.15 * clocks["none"]
