# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a semi-Lagrangian window reads past the faces of the domain
(`neurde/solver/finite_volume/transport/ghosts.py`): the ghost layers one by one, and the boxes
they close.

The layers are checked as the populations they are; the boxes against exact symmetries
of the physics (a slip wall is the mirror of the periodic box twice as long) and against
the states no boundary may move (a uniform gas at rest, a uniform stream through open
ends or held by a fixed state).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    FixedStateFace,
    GhostSpec,
    OutflowFace,
    PeriodicFace,
    ReflectiveFace,
    SplitFace,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.transport.ghosts import DomainEdges
from tests.support.cases import compose_case
from tests.support.finite_volume_sl import (
    box,
    painted,
    reflective_walls,
    stepped,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume

OUTFLOW = OutflowFace(type="outflow")
WALL = ReflectiveFace(type="reflective")
CELLS = 64
LENGTH = 0.5
AMPLITUDE = 0.05
GAMMA = 1.4


def edges_of(
    solver, faces: dict[str, tuple[GhostSpec, GhostSpec]], *, radius: int = 2
) -> DomainEdges:
    return DomainEdges.build(
        kinetics=solver.kinetics,
        frames=solver.frames,
        grid=solver.context.grid,
        boundary=BoundaryState(faces),
        radius=radius,
        time=torch.zeros(1, dtype=solver.numeric.dtype),
        dt=0.0,
    )


def own_entries(solver, fields) -> dict[str, dict]:
    own = solver.kinetics.frame_of(
        fields.observables["velocity"], fields.observables["temperature"]
    )
    return {
        population.label: solver.frames.stencil_entries(
            fields.dists[population.label],
            own,
            dim=solver.context.grid.D,
            grad_contract=population.grad_contract,
        )
        for population in solver.kinetics.populations.populations
    }


def standing_wave(x: torch.Tensor) -> torch.Tensor:
    """Density of a cosine, even about both ends of the half box."""
    return 1.0 + AMPLITUDE * torch.cos(2.0 * math.pi * x)


def adiabatic_pressure(x: torch.Tensor) -> torch.Tensor:
    return 1.0 + GAMMA * (standing_wave(x) - 1.0)


@pytest.fixture(scope="module")
def half_box():
    _, solver = box(*reflective_walls(CELLS, LENGTH))
    fields = painted(solver, standing_wave, pressure=adiabatic_pressure)
    return solver, fields, own_entries(solver, fields)


def test_the_cell_beyond_an_open_face_is_the_cell_at_it_and_beyond_a_wall_its_mirror(
    half_box,
) -> None:
    """What the split update reads past a face is the observables of one ghost cell: the cell at
    an open face, its mirror image (the velocity normal to the wall reversed) at a wall,
    and the other cells' neighbours are the next cells."""
    solver, _, _ = half_box
    moving = painted(
        solver,
        standing_wave,
        velocity=lambda x: 0.3 * torch.sin(2.0 * math.pi * x),
        pressure=adiabatic_pressure,
    )
    observables = {
        name: moving.observables[name]
        for name in ("density", "velocity", "temperature")
    }

    open_ends = edges_of(solver, {"x": (OUTFLOW, OUTFLOW)}).neighbours(observables, 0)
    walls = edges_of(solver, {"x": (WALL, WALL)}).neighbours(observables, 0)

    for name, observable in observables.items():
        for beyond in (open_ends, walls):
            assert torch.equal(beyond.lower[name][..., 1:], observable[..., :-1])
            assert torch.equal(beyond.upper[name][..., :-1], observable[..., 1:])
        assert torch.equal(open_ends.lower[name][..., 0], observable[..., 0])
        assert torch.equal(open_ends.upper[name][..., -1], observable[..., -1])
    velocity = observables["velocity"]
    assert torch.equal(walls.lower["velocity"][:, 0, 0], -velocity[:, 0, 0])
    assert torch.equal(walls.upper["velocity"][:, 0, -1], -velocity[:, 0, -1])
    assert float(velocity[:, 0].abs().max()) > 1e-3
    for name in ("density", "temperature"):
        assert torch.equal(walls.lower[name][..., 0], observables[name][..., 0])


def test_the_cell_beyond_a_fixed_state_is_that_state_and_beyond_a_wrap_the_other_end(
    half_box,
) -> None:
    solver, fields, _ = half_box
    observables = {
        name: fields.observables[name]
        for name in ("density", "velocity", "temperature")
    }
    state = FixedStateFace(type="fixed_state", state=(0.8, 0.3, 1.2))

    held = edges_of(solver, {"x": (state, OUTFLOW)}).neighbours(observables, 0)
    around = edges_of(
        solver,
        {"x": (PeriodicFace(type="periodic"), PeriodicFace(type="periodic"))},
    ).neighbours(observables, 0)

    assert float(held.lower["density"][..., 0]) == 0.8
    assert float(held.lower["velocity"][0, 0, 0]) == 0.3
    assert float(held.lower["temperature"][..., 0]) == 1.2 / 0.8
    assert torch.equal(held.upper["density"][..., -1], observables["density"][..., -1])
    for name, observable in observables.items():
        assert torch.equal(around.lower[name][..., 0], observable[..., -1])
        assert torch.equal(around.upper[name][..., -1], observable[..., 0])


def test_a_split_face_gives_each_part_of_it_its_own_ghost_cell() -> None:
    """On a face chosen along its tangent the ghost cell repeats the cell at it where
    the tangent coordinate is at most the threshold and mirrors it past it, for observables
    that carry a channel axis."""
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        ["~case.solver.transport", "++case.solver.transport={type: semi_lagrangian}"],
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    cells = solver.context.grid.counts
    centres = solver.context.grid.cell_centers(
        0, device=torch.device("cpu"), dtype=torch.float64
    )
    threshold = float(centres[cells[0] // 2])
    face = SplitFace(
        type="split", threshold=threshold, below_or_equal=OUTFLOW, above=WALL
    )
    painted_state = painted_2d(solver)
    observables = {
        name: painted_state.observables[name]
        for name in ("density", "velocity", "temperature")
    }
    observables["velocity"] = (
        observables["velocity"] + 0.2
    )  # a normal velocity to mirror

    beyond = edges_of(
        solver, {"x": (OUTFLOW, OUTFLOW), "y": (face, OUTFLOW)}
    ).neighbours(observables, 1)

    open_side = (centres <= threshold).reshape(1, -1)
    edge = observables["velocity"][:, 1, :, 0]
    expected = torch.where(open_side, edge, -edge)
    assert 0 < int(open_side.sum()) < cells[0]
    assert torch.equal(beyond.lower["velocity"][:, 1, :, 0], expected)
    assert torch.equal(
        beyond.lower["velocity"][:, 0, :, 0], observables["velocity"][:, 0, :, 0]
    )


def painted_2d(solver):
    """A gas with a density gradient and a shear, on the two-dimensional box."""
    from tests.support.fields import field_axes_from_mesh_primitives

    numeric = solver.numeric
    x, y = (
        solver.context.grid.cell_centers(
            axis, device=numeric.device, dtype=numeric.dtype
        )
        for axis in (0, 1)
    )
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    rho = 1.0 + 0.1 * torch.sin(2 * math.pi * xx) * torch.cos(2 * math.pi * yy)
    observables = field_axes_from_mesh_primitives(
        rho,
        torch.stack((0.2 * yy, 0.1 * xx), dim=-1),
        torch.ones_like(xx),
        mass=solver.kinetics.populations.mass_observable,
        spatial_ndim=2,
        velocity_components=int(solver.lattice.D),
        R_specific=float(solver.physics.physics_parameters.R_specific),
    )
    return solver.seed_populations_from_observables(
        solver.initialize_from_primitives(observables)
    )


def test_a_box_needs_both_faces_of_an_axis_to_wrap_or_neither(half_box) -> None:
    solver, _, entries = half_box
    with pytest.raises(ValueError, match="both faces"):
        edges_of(solver, {"x": (PeriodicFace(type="periodic"), OUTFLOW)}).extend(
            entries
        )


def test_a_slip_walled_box_is_the_half_of_the_periodic_box_twice_as_long() -> None:
    """A standing wave between two walls and the same wave on a periodic box twice as
    long are one flow: the box is mirror symmetric, and so are the ghost layers, so
    the states agree cell by cell (the walls hold the mirrored half the periodic box
    has)."""
    steps = 30
    _, walled = box(*reflective_walls(CELLS, LENGTH))
    _, periodic = box()
    after_walls = stepped(
        walled, painted(walled, standing_wave, pressure=adiabatic_pressure), steps
    )
    after_periodic = stepped(
        periodic, painted(periodic, standing_wave, pressure=adiabatic_pressure), steps
    )

    for name in ("density", "temperature"):
        walls = after_walls.observables[name][0, 0]
        both = after_periodic.observables[name][0, 0]
        assert torch.allclose(walls, both[:CELLS], rtol=0.0, atol=1e-11)
        assert torch.allclose(both, both.flip(0), rtol=0.0, atol=1e-11)
    # The wave is not still: the comparison is not between two uniform boxes.
    moved = after_walls.observables["density"][0, 0] - 1.0
    assert float(moved.abs().max()) > 0.5 * AMPLITUDE
    assert float(after_walls.observables["velocity"][0, 0].abs().max()) > 1e-3


def test_the_mass_of_an_open_box_changes_by_the_flow_through_its_end_faces() -> None:
    """
    The transport conserves the mass of the cells to roundoff.

    A Sod tube in a box of 16 open cells keeps its mass until a wave reaches an end
    face. After that the mass changes by what flows through the two end faces (the ghost
    cell is the edge cell, so the flow is that of the edge cell), and the periodic box
    of the same tube does not change at all.
    """
    cells = 16
    overrides = [f"++case.discretization.spatial.grid=[{cells}]"]

    def tube(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x < 0.5, 1.0, 0.125).to(x.dtype)

    def tube_pressure(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x < 0.5, 0.15, 0.015).to(x.dtype)

    _, open_box = box("boundary_conditions=open_ends", *overrides)
    _, closed_box = box(*overrides)
    dx = float(open_box.context.grid.dx)
    opened = painted(open_box, tube, pressure=tube_pressure)
    closed = painted(closed_box, tube, pressure=tube_pressure)
    mass = float(opened.observables["density"].sum())
    flow = 0.0
    for step in range(1, 13):
        density = opened.observables["density"]
        speed = opened.observables["velocity"][0, 0]
        before = (density[0, 0, 0] * speed[0], density[0, 0, -1] * speed[-1])
        opened = stepped(open_box, opened, 1)
        closed = stepped(closed_box, closed, 1)
        flow += float(opened.observables["dt"]) / dx * float(before[0] - before[1])
        change = float(opened.observables["density"].sum()) - mass
        if step == 5:
            assert abs(change) < 1e-12, "no wave has reached an end face yet"
        assert float(closed.observables["density"].sum()) == pytest.approx(
            mass, rel=1e-12
        )
    assert abs(change) > 1e-7
    assert change == pytest.approx(flow, rel=1e-3)


@pytest.mark.parametrize(
    ("faces", "speed"),
    [
        (
            [
                "++case.boundary_conditions.x.low.type=reflective",
                "++case.boundary_conditions.x.high.type=reflective",
            ],
            0.0,
        ),
        ([], 0.3),
        (
            [
                "++case.boundary_conditions.x.low="
                "{type: fixed_state, state: [1.0, 0.3, 1.0]}"
            ],
            0.3,
        ),
    ],
    ids=("walls-at-rest", "open-stream", "inflow-outflow"),
)
def test_a_uniform_gas_is_not_moved_by_the_boundary(
    faces: list[str], speed: float
) -> None:
    """The state no boundary condition may disturb: a gas at rest between walls, and a
    stream through open ends or held by a fixed state that is the stream's own."""
    _, solver = box("boundary_conditions=open_ends", *faces)
    fields = painted(
        solver, torch.ones_like, velocity=lambda x: torch.full_like(x, speed)
    )

    after = stepped(solver, fields, 10)

    assert torch.allclose(
        after.observables["density"],
        torch.ones_like(after.observables["density"]),
        rtol=0.0,
        atol=1e-12,
    )
    assert torch.allclose(
        after.observables["velocity"][0, 0],
        torch.full_like(after.observables["velocity"][0, 0], speed),
        rtol=0.0,
        atol=1e-12,
    )


def populations_beyond(half_box, faces):
    solver, fields, _ = half_box
    edges = edges_of(solver, faces, radius=1)
    populations = {
        label: fields.dists[label] for label in solver.kinetics.populations.labels
    }
    return solver, fields, edges.beyond(populations, fields.observables, 0)


def test_the_cell_beyond_a_periodic_end_is_the_cell_of_the_other_end(half_box) -> None:
    wrap = PeriodicFace(type="periodic")
    solver, fields, (low, high) = populations_beyond(half_box, {"x": (wrap, wrap)})
    for label, ghost in low.populations.items():
        assert torch.equal(ghost, fields.dists[label][..., -1:])
        assert torch.equal(high.populations[label], fields.dists[label][..., :1])
    assert torch.equal(low.velocity, fields.observables["velocity"][..., -1:])
    assert torch.equal(high.temperature, fields.observables["temperature"][..., :1])


def test_the_cell_beyond_a_wall_has_the_mass_of_the_cell_and_the_other_velocity(
    half_box,
) -> None:
    """The ghost of a slip wall holds the cell's mass in every population and moves the other
    way: the frame is the one of the reversed velocity, and the moments odd in the normal
    change sign (the layers of the extension, which these are the first of)."""
    solver, _, _ = half_box
    moving = painted(
        solver,
        standing_wave,
        velocity=lambda x: 0.3 * torch.sin(2.0 * math.pi * x),
        pressure=adiabatic_pressure,
    )
    edges = edges_of(solver, {"x": (WALL, WALL)}, radius=1)
    populations = {
        label: moving.dists[label] for label in solver.kinetics.populations.labels
    }
    low, high = edges.beyond(populations, moving.observables, 0)

    velocity = moving.observables["velocity"]
    assert torch.equal(low.velocity[:, 0], -velocity[:, 0, :1])
    assert torch.equal(high.velocity[:, 0], -velocity[:, 0, -1:])
    assert float(velocity[:, 0].abs().max()) > 1e-3
    mass = solver.kinetics.populations.mass_label
    torch.testing.assert_close(
        low.populations[mass].sum(dim=1), moving.dists[mass][..., :1].sum(dim=1)
    )
    torch.testing.assert_close(
        high.populations[mass].sum(dim=1), moving.dists[mass][..., -1:].sum(dim=1)
    )
    ghosts = {"low": low, "high": high}
    cells = {"low": slice(0, 1), "high": slice(-1, None)}
    for side, ghost in ghosts.items():
        frame = solver.kinetics.frame_of(ghost.velocity, ghost.temperature)
        own = solver.kinetics.frame_of(
            velocity[..., cells[side]],
            moving.observables["temperature"][..., cells[side]],
        )
        for population in solver.kinetics.populations.populations:
            label = population.label
            carried = solver.frames.raw_population_moments(
                ghost.populations[label], frame, grad_contract=population.grad_contract
            )
            cell = solver.frames.raw_population_moments(
                moving.dists[label][..., cells[side]],
                own,
                grad_contract=population.grad_contract,
            )
            for exponent, value in cell.items():
                sign = -1.0 if exponent[0] % 2 else 1.0
                torch.testing.assert_close(
                    carried[exponent], sign * value, rtol=1e-10, atol=1e-12
                )
