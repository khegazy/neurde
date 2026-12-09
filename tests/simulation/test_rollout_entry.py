# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/simulation/rollout_entry.py` as the LBM family implements it: the context
moves into the solver's units before anything is derived from it, and comes back when
the rollout dies."""

from __future__ import annotations

from tests.support.solvers import (
    fresh_solver_for,
    unit_states_until_a_rollout_fails,
)


def test_the_rollout_moves_the_context_before_refreshing_the_grid_state() -> None:
    """What the solver derives is derived in the solver's units."""
    solver = fresh_solver_for("testing/minimal", variant="SI_scaled")

    refreshed_in_solver_units, _ = unit_states_until_a_rollout_fails(solver)

    assert refreshed_in_solver_units == [True]


def test_the_context_comes_back_to_the_case_units_when_the_rollout_dies() -> None:
    solver = fresh_solver_for("testing/minimal", variant="SI_scaled")

    _, in_solver_units_afterwards = unit_states_until_a_rollout_fails(solver)

    assert not in_solver_units_afterwards
