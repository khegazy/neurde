# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The boundary wrapper (`neurde.solver.lbm.boundaries.wrapper`): it carries the case's
periodicity into the stream it is handed."""

from __future__ import annotations

import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.boundaries.wrapper import BoundaryWrapper
from tests.support.assertions import present
from tests.support.contexts import CPU64
from tests.support.lbm import lbm_solver, sponge_solver
from tests.support.physics import standard_stream
from tests.support.solvers import solver_for


def test_wrapper_rebuilds_open_gather_indices() -> None:
    grid = (16, 8)
    stream = standard_stream([0.0, 0.0])
    stream.initialize_streaming(grid)
    wrapper = BoundaryWrapper([], CPU64, periodic_dimensions=[])

    wrapper.spatial_update(grid, stream)

    assert stream.periodic_axes == frozenset()
    gather = present(stream.shift_spatial_indices_minus)[0]
    links = stream.lattice.integer_links
    for q in range(stream.lattice.Q):
        ex = int(links[q, 0])
        if ex > 0:
            assert torch.all(gather[0, q, 0, :] == 0)
        if ex < 0:
            assert torch.all(gather[0, q, -1, :] == grid[0] - 1)


def test_a_wrapper_acts_through_its_conditions_and_then_its_sponge() -> None:
    """The sponge owns no face, so it is not among the conditions a face is addressed
    through, and it acts after every one of them."""
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=(16, 8))
    wrapper = kinetic_solver_of(solver).boundary_conditions
    assert isinstance(wrapper, BoundaryWrapper)

    assert wrapper.sponge is not None
    assert wrapper.sponge not in wrapper.conditions
    assert wrapper.children[-1] is wrapper.sponge
    assert wrapper.children[:-1] == wrapper.conditions


def test_a_wrapper_with_no_sponge_has_only_its_conditions() -> None:
    wrapper = BoundaryWrapper([], CPU64, periodic_dimensions=[])

    assert wrapper.sponge is None
    assert wrapper.children == []


def test_a_stream_wraps_every_axis_until_a_boundary_policy_says_otherwise() -> None:
    assert standard_stream([0.0, 0.0]).periodic_axes == frozenset({0, 1})


def test_the_stream_of_a_solver_wraps_the_axes_that_the_case_leaves_periodic() -> None:
    periodic = lbm_solver(solver_for("testing/minimal"))
    open_domain = lbm_solver(solver_for("flow_around_objects/cylinder"))

    assert periodic.transport.periodic_axes == frozenset({0, 1})
    assert open_domain.transport.periodic_axes == frozenset()
