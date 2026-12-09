# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The default time stepping (`neurde/solver/base/timestepping.py`): `FixedStep` accepts
every trial and refuses nothing, and the lattice solver states it."""

from __future__ import annotations

from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.timestepping import FixedStep
from tests.support.solvers import solver_for


def test_an_lbm_solver_states_the_policy_that_accepts_every_trial() -> None:
    solver = solver_for("testing/minimal_weakly")
    policy = kinetic_solver_of(solver).step_policy
    fields = Fields.empty()

    assert isinstance(policy, FixedStep)
    assert policy.judge(policy.begin_trial(fields), fields) == (True, fields)
    assert policy.on_reject(consecutive_fails=1) == (False, None)
