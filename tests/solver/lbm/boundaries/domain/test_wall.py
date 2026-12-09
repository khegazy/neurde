# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/solver/lbm/boundaries/domain/wall.py`: the no-slip wall on a domain face,
halfway bounce-back, applied to a real solver's own face."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.boundaries import Neuman, Wall
from neurde.solver.lbm.boundaries.wrapper import BoundaryWrapper
from tests.support.ibm import lattice_fields
from tests.support.lbm import (
    boundary_of,
    face_boundary_solver,
    kinetic_solver_of,
    lbm_solver,
)
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
GRID = (6, 5)


def random_populations(q: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(1, q, *GRID, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize(
    ("axis", "side"), [("x", "low"), ("x", "high"), ("y", "low"), ("y", "high")]
)
def test_a_wall_face_returns_what_left_through_it_and_touches_nothing_else(
    axis: str, side: str
) -> None:
    """After the stream, the unknown channels of the face row are the post-collision
    population the node sent out along the opposite channel; every other entry stays."""
    solver = face_boundary_solver("wall", grid=GRID, axis=axis, side=side, case=CASE)
    solver = lbm_solver(solver)
    lattice = solver.lattice
    wall = boundary_of(solver, Wall)
    streamed = random_populations(lattice.Q, seed=1)
    collided = random_populations(lattice.Q, seed=2)
    fields = lattice_fields(
        GRID, velocity=[0.0, 0.0], dists={"F": streamed.clone(), "F_collided": collided}
    )

    out = wall(solver, fields).dists["F"]

    dim = "xy".index(axis)
    n_out = 1.0 if side == "high" else -1.0
    unknown = lattice.inflow_channels(dim, n_out)
    opposite = lattice.opposite_channels
    expected = streamed.clone()
    row: list[slice | int] = [slice(None)] * 2
    row[dim] = -1 if side == "high" else 0
    face = (slice(None), slice(None), *row)
    for q in unknown.tolist():
        expected[(slice(None), q, *row)] = collided[
            (slice(None), int(opposite[q]), *row)
        ]
    assert torch.equal(out, expected)
    assert len(unknown) == 3
    assert out[face].shape[1] == lattice.Q


def test_a_wall_goes_after_the_other_faces_so_a_corner_stays_a_wall() -> None:
    solver = fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid={list(GRID)}".replace(" ", ""),
        "~case.boundary_conditions",
        "+case.boundary_conditions={x: {low: {type: wall}, high: {type: wall}}, "
        "y: {low: {type: neuman}, high: {type: neuman}}}",
    )
    wrapper = kinetic_solver_of(solver).boundary_conditions
    assert isinstance(wrapper, BoundaryWrapper)
    conditions = wrapper.conditions
    assert [type(condition) for condition in conditions] == [Neuman, Wall]


def test_a_physics_with_a_second_population_refuses_a_wall_face() -> None:
    """The energy population of a gas has no wall condition here: refused when built."""
    with pytest.raises(NotImplementedError, match="single-population"):
        face_boundary_solver("wall", grid=GRID, axis="y", side="low")


@pytest.mark.parametrize("shifts", ["[0.3,0.0]", "[0.0,0.3]"])
def test_a_wall_face_refuses_a_shifted_lattice(shifts: str) -> None:
    """
    Halfway bounce-back is at rest in the frame of the integer links, which moves at the
    shift.

    A gas at rest between two wall faces then drifts at 0.28 to 0.30 for a shift of 0.3,
    so the build refuses the pair.
    """
    with pytest.raises(NotImplementedError, match="shifted lattice"):
        face_boundary_solver(
            "wall",
            grid=GRID,
            axis="y",
            side="low",
            case=CASE,
            overrides=(f"case.lattice.shifts={shifts}",),
        )
