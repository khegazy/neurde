# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The initial state of the cases that start from a flow around link-wall obstacles
leaves the flow at rest inside them (`CaseObstacles.link_wall_mask`)."""

from __future__ import annotations

import pytest
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.solvers import fresh_solver_for


@pytest.mark.parametrize(
    "case", ["flow_around_objects/cylinder", "ibm/cylinder_link_wall"]
)
def test_the_flow_is_at_rest_inside_the_obstacles_a_case_starts_from(case: str) -> None:
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)

    velocity = initial_fields(run_cfg, solver).observables["velocity"]

    solid = kinetic_solver_of(solver).obstacles.case.link_wall_mask
    assert solid is not None and bool(solid.any())
    assert float(velocity[:, :, solid].abs().max()) == 0.0
    assert float(velocity[:, :, ~solid].abs().max()) > 0.0
