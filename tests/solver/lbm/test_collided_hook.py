# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The hook between the collision and the streaming of a lattice Boltzmann step."""

from __future__ import annotations

import torch
from neurde.fields import PartitionView
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
REST = 0
"""The link of a population that does not move."""


def test_a_hook_sees_the_collided_populations_and_what_it_changes_is_what_streams() -> (
    None
):
    """The populations the hook is given are the collision's, and a change to one that
    does not move stays where it was put when the step is over."""
    solver = fresh_solver_for(CASE)
    solver = lbm_solver(solver)
    start = initial_fields(compose_case(CASE), solver)
    seen: list[torch.Tensor] = []

    def bump(dists: PartitionView) -> None:
        collided = dists["F_collided"]
        seen.append(collided.clone())
        collided[0, REST, 5, 7] += 0.5

    with torch.no_grad():
        _, plain = solver.trial(start.clone())
        solver.collided_hook = bump
        try:
            _, bumped = solver.trial(start.clone())
        finally:
            solver.collided_hook = None

    difference = bumped.dists["F"] - plain.dists["F"]
    expected = torch.zeros_like(difference)
    expected[0, REST, 5, 7] = 0.5
    torch.testing.assert_close(difference, expected, rtol=0.0, atol=1e-15)
    collision = start.clone()
    solver.collide(collision)
    torch.testing.assert_close(seen[0], collision.dists["F_collided"])
