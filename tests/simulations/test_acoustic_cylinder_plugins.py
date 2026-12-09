# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Per-case initial conditions of ``flow_around_objects/cylinder_acoustic``: the case's
own ``initialize`` on a real solver paints macroscopic fields only."""

from __future__ import annotations

import pytest
import torch
from neurde.forcing.laws.multipole import MultipoleSourcesLaw
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, solver_default_dtype


def test_isothermal_initial_conditions_f_only() -> None:
    run_cfg = compose_case(
        "flow_around_objects/cylinder_acoustic",
        ["case.discretization.spatial.grid=[32,24]"],
    )
    solver, discretization = build_solver(run_cfg)

    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields

    assert fields.mesoscopic == {}
    assert len(fields.dists) == 0
    assert set(fields.observables) == {"density", "velocity", "temperature"}
    assert fields.observables["density"].shape == (1, 1, 32, 24)
    assert fields.observables["velocity"].shape == (1, 2, 32, 24)
    assert fields.observables["temperature"].shape == (1, 1, 32, 24)


def test_the_case_carries_the_dipole_it_authors() -> None:
    """The entropic collision with positivity clipping and the extended closure are inside
    the multipole gates: the dipole block is applied, not composed and ignored."""
    run_cfg = compose_case(
        "flow_around_objects/cylinder_acoustic",
        ["case.discretization.spatial.grid=[32,24]"],
    )

    solver, _ = build_solver(run_cfg)

    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    assert [source.type for source in law.current_sources] == ["dipole"]


def kicked_cells(overrides: list[str]) -> tuple[tuple[int, int], tuple[int, int]]:
    """The bounding box ``((x0, x1), (y0, y1))``, ends included, of the cells where the
    painted velocity has a cross-stream part."""
    run_cfg = compose_case("flow_around_objects/cylinder_acoustic", overrides)
    solver, discretization = build_solver(run_cfg)
    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields
    across = fields.observables["velocity"][0, 1] != 0.0
    xs, ys = torch.nonzero(across, as_tuple=True)
    return (
        (int(xs.min()), int(xs.max())),
        (int(ys.min()), int(ys.max())),
    )


def test_the_kick_follows_the_cylinder_of_the_case() -> None:
    """The kick sits from one to three radii behind the centre, and the cells within
    half a radius of it across, wherever the case puts the cylinder and whatever its
    radius."""
    assert kicked_cells([]) == ((110, 129), (115, 125))
    grid = "case.discretization.spatial.grid=[200,100]"
    shifted = kicked_cells([grid, "case.obstacles.0.center.cell=[40,50]"])
    assert shifted == ((50, 69), (45, 55))
    moved = kicked_cells(
        [
            grid,
            "case.obstacles.0.center.cell=[60,30]",
            "case.obstacles.0.radius=6",
        ]
    )
    assert moved == ((66, 77), (27, 33))


@pytest.mark.parametrize("radius", [6, 8])
def test_the_kick_is_symmetric_about_the_centre_of_the_cylinder(radius: int) -> None:
    """An integer centre and an even radius leave as many kicked cells below the centre
    as above it."""
    _, (low, high) = kicked_cells(
        [
            "case.discretization.spatial.grid=[200,100]",
            "case.obstacles.0.center.cell=[40,50]",
            f"case.obstacles.0.radius={radius}",
        ]
    )

    assert 50 - low == high - 50 == radius // 2


def test_the_kick_and_the_solid_share_the_frame_of_the_authored_position() -> None:
    """A centre authored as the middle of a cell is the middle of the solid, and the
    kick starts one radius downstream of that same middle."""
    run_cfg = compose_case(
        "flow_around_objects/cylinder_acoustic",
        [
            "case.discretization.spatial.grid=[200,100]",
            "case.obstacles.0.center.cell=[40,50]",
        ],
    )
    solver, _ = build_solver(run_cfg)
    solid = present(kinetic_solver_of(solver).obstacles.case.link_wall_mask)
    xs, ys = torch.nonzero(solid, as_tuple=True)

    (x_first, _), _ = kicked_cells(
        [
            "case.discretization.spatial.grid=[200,100]",
            "case.obstacles.0.center.cell=[40,50]",
        ]
    )

    middle_x = (int(xs.min()) + int(xs.max())) / 2
    middle_y = (int(ys.min()) + int(ys.max())) / 2
    radius = (int(xs.max()) - int(xs.min())) / 2
    assert (middle_x, middle_y) == (40.0, 50.0)
    assert x_first == middle_x + radius
