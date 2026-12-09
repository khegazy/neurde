# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/consumers.py`: what a binding does to a solver, and what it
records.

Each consumer is applied to the real solver of a ``testing/control_*`` or
``motion/*`` case. A drive that is not on the carrier cannot be checked against the
rollout it produced, so the recorded value is read back beside the state it moved.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.fields import Fields
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.forcing.laws.multipole import MultipoleSourcesLaw
from neurde.obstacles.geometry import Box, Cylinder
from neurde.obstacles.identity import obstacle_output_key
from neurde.runtime.control.apply_plan import apply_binding_plan, obstacles_in_cells
from neurde.runtime.control.compiled import BindingApplyPlan
from neurde.runtime.control.consumers import (
    apply_forcing_params,
    apply_geometry_params,
    in_solver_frame,
)
from neurde.runtime.control.targets import ForcingParamTarget
from tests.support.assertions import extra, narrow, present
from tests.support.cases import (
    RADIUS_RAMP_IN_LENGTHS,
    UNIT_VARIANTS,
    compose_case,
)
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import bound_geometry, forcing_law_of, lbm_solver
from tests.support.solvers import fresh_solver_for, solver_units

FORCING_RAMP = "testing/control_forcing_ramp"
RADIUS_RAMP = "motion/cylinder_radius_ramp"


def test_a_driven_forcing_knob_reaches_the_law_and_the_carrier() -> None:
    """
    The value goes two places on purpose.

    Into the law, because that is what changes the physics; onto the carrier, because a
    drive that is not on disk cannot be checked against the rollout it produced.
    """
    solver = fresh_solver_for(FORCING_RAMP)
    fields = Fields.ephemeral()

    apply_forcing_params(solver, fields, {ForcingParamTarget("rate"): 0.75})

    assert float(forcing_law_of(solver, LinearForcingTerm).rate) == 0.75
    assert fields.forcing["rate"] == 0.75


def test_a_driven_source_knob_is_recorded_under_the_sources_name() -> None:
    """A source's gain reaches the law and lands on disk as `<control_id>_gain`."""
    solver = fresh_solver_for("testing/control_source_drive")
    fields = Fields.ephemeral()
    target = ForcingParamTarget(param="gain", source="pulse")

    apply_forcing_params(solver, fields, {target: 0.4})

    law = forcing_law_of(solver, MultipoleSourcesLaw)
    assert float(law.drive_gain[0]) == 0.4
    assert fields.forcing["pulse_gain"] == 0.4


def test_a_driven_value_is_converted_to_the_units_the_solver_is_in() -> None:
    """
    A track is authored in the case's units; inside the rollout's bracket the solver
    computes in lattice units, so a driven inlet velocity arrives divided by the factor
    the unit table declared for it.

    Outside the bracket it is already in the case's.
    """
    solver = fresh_solver_for("testing/control_inlet_ramp", *UNIT_VARIANTS["SI_scaled"])
    factor = present(solver.context.units["x_low_velocity_x"].factor)
    assert factor != 1.0, "the case must convert the velocity for this to mean anything"

    assert in_solver_frame(solver, "x_low_velocity_x", 0.05) == 0.05
    with solver_units(solver):
        converted = in_solver_frame(solver, "x_low_velocity_x", 0.05)
    assert converted == pytest.approx(0.05 / factor, rel=1e-14)


def test_a_driven_source_position_is_applied_in_cells_and_recorded_in_lengths() -> None:
    """A position is a length in the case's units; the law places the source on the cell
    grid, so it is divided by the length one cell measures (0.01) while the other
    component stays where the source is authored: the middle of cell 44, 44.5 cells from
    the corner."""
    solver = fresh_solver_for(
        "testing/control_source_drive", *UNIT_VARIANTS["SI_scaled"]
    )
    fields = Fields.ephemeral()
    law = forcing_law_of(solver, MultipoleSourcesLaw)
    glider = 2
    target = ForcingParamTarget(param="position", source="glider", axis="x")

    with solver_units(solver):
        apply_forcing_params(solver, fields, {target: 0.5})

        assert law.drive_position[glider].tolist() == pytest.approx([50.0, 44.5])
        assert fields.forcing["glider_position_x"] == pytest.approx(50.0)
        assert law.position_driven[glider]


def test_a_driven_forcing_rate_is_recorded_as_the_track_says() -> None:
    """The recorded drive follows the case's own sine track step by step, in the law
    too."""
    control = compose_case(FORCING_RAMP).runtime_control
    assert control is not None
    track = control.tracks["rate_ramp"]
    assert extra(track, "center") is not None and extra(track, "amp") is not None
    assert extra(track, "omega") is not None
    solver = fresh_solver_for(FORCING_RAMP)
    assert solver.runtime_control is not None
    steps = range(0, 21, 5)

    recorded: list[float] = []
    for step in steps:
        fields = Fields.ephemeral()
        solver.runtime_control.step(
            solver, t=0.0, accepted_step=step, dt=1.0, fields=fields
        )
        recorded.append(fields.forcing["rate"])
        assert float(forcing_law_of(solver, LinearForcingTerm).rate) == pytest.approx(
            recorded[-1]
        )

    assert recorded == pytest.approx(
        [
            float(extra(track, "center"))
            + float(extra(track, "amp")) * math.sin(float(extra(track, "omega")) * step)
            for step in steps
        ]
    )
    assert recorded[0] != recorded[-1], "a constant series would pass a golden"


FV_CYLINDER = (
    "case.discretization.spatial.grid=[16,16]",
    "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, "
    "control_id: body, center: [0.5, 0.5], radius: 0.15, "
    "wall: {type: solid_wall, reconstruction: grad}}]",
    "++case.runtime_control.tracks.r={type: linear, time: accepted_step, "
    "t0: 0, t1: 4, y0: 0.15, y1: 0.2}",
    "++case.runtime_control.bindings=[{track: r, target: geometry.body.params.radius}]",
)
"""A finite-volume box with a link-wall cylinder whose radius a track of the accepted
step drives from 0.15 to 0.2."""


def test_a_driven_geometry_scalar_is_recorded_under_the_obstacles_name() -> None:
    """`<id>_radius`, so a reader can tell which obstacle a drive belonged to."""
    solver = fresh_solver_for("testing/finite_volume_2d_uniform", *FV_CYLINDER)
    fields = uniform_fields(solver)

    apply_geometry_params(solver, fields, updates={"body": {"radius": 17.0}})

    assert fields.obstacles[obstacle_output_key("body", "radius")] == 17.0
    assert (
        float(
            bound_geometry(
                finite_volume_solver(solver).obstacles.walls, Cylinder
            ).radius
        )
        == 17.0
    )


def test_the_radius_track_of_a_driven_cylinder_re_masks_the_grid() -> None:
    solver = fresh_solver_for("testing/finite_volume_2d_uniform", *FV_CYLINDER)
    walls = present(finite_volume_solver(solver).obstacles.walls)
    obstacle = bound_geometry(walls, Cylinder)
    fields = uniform_fields(solver)
    solid_before = int(walls.solid.sum().item())
    assert solver.runtime_control is not None

    solver.runtime_control.step(solver, t=0.0, accepted_step=4, dt=0.1, fields=fields)

    assert float(obstacle.radius) == pytest.approx(0.2 * 16)
    assert int(walls.solid.sum().item()) > solid_before


def test_an_obstacle_authored_in_lengths_is_built_in_cells() -> None:
    solver = fresh_solver_for(RADIUS_RAMP, *RADIUS_RAMP_IN_LENGTHS)
    lattice = fresh_solver_for(RADIUS_RAMP)
    obstacle = bound_geometry(lbm_solver(solver).obstacles.walls, Cylinder)
    reference = present(lbm_solver(lattice).obstacles.walls).bound_obstacles[0].geometry

    assert obstacle.radius == pytest.approx(12.0, rel=1e-12)
    assert obstacle.center.tolist() == pytest.approx([100.0, 100.0], rel=1e-12)
    assert torch.equal(obstacle.mask, reference.mask)


def test_a_radius_driven_on_a_finite_volume_grid_is_applied_in_its_cells() -> None:
    """A finite-volume case in lattice units has a cell of 0.0125 (a 0.5 long domain of 40
    cells), not 1: the cylinder authored with radius 0.05 is 4 cells, and a track that holds
    0.05 holds 4 cells, not a twentieth of one."""
    solver = fresh_solver_for(
        "ibm/cylinder_finite_volume",
        "case.discretization.spatial.grid=[40,24]",
        "case.discretization.spatial.length=[0.5,0.3]",
        "~case.obstacles.0.center",
        "+case.obstacles.0.center=[0.25,0.15]",  # the middle of the box
        "case.obstacles.0.radius=0.05",
        "case.discretization.temporal.length=0.005",
    )
    obstacle = present(finite_volume_solver(solver).obstacles.immersed).obstacles[0]
    plan = BindingApplyPlan(
        geometry_params={"body": {"radius": 0.05, "low.x": 0.1}},
        obstacle_centers={"body": {"x": 0.25}},
    )

    cells = obstacles_in_cells(solver, plan)

    assert float(narrow(obstacle.geometry, Cylinder).radius) == pytest.approx(
        4.0, rel=1e-12
    )
    assert cells.geometry_params["body"] == pytest.approx({"radius": 4.0, "low.x": 8.0})
    assert cells.obstacle_centers == {"body": {"x": pytest.approx(19.5)}}


def test_a_driven_wall_velocity_is_measured_in_cells_per_step() -> None:
    """A box face moving at 0.5 m/s in a case whose cell is 0.01 m and step 0.002 s is
    moving 0.1 cells a step: `C_u = C_x / C_t`."""
    solver = fresh_solver_for(RADIUS_RAMP, *UNIT_VARIANTS["SI_scaled"])
    conversion = solver.context.units.conversion
    plan = BindingApplyPlan(
        obstacle_centers={"body": {"x": 1.0}},
        obstacle_velocities={"body": {"x": 0.5}},
        wall_velocities_only={"body": {"x": 0.5}},
        geometry_params={"body": {"radius": 0.12, "low.x": 0.3}},
        geometry_wall_vels={"body": {"x": 0.5}},
        geometry_radius_dots={"body": 0.5},
    )

    cells = obstacles_in_cells(solver, plan)

    assert conversion.C_x == pytest.approx(0.01) and conversion.C_t == pytest.approx(
        0.002
    )
    assert cells.obstacle_centers == {"body": {"x": pytest.approx(99.5)}}
    assert cells.geometry_params["body"] == pytest.approx(
        {"radius": 12.0, "low.x": 30.0}
    )
    for velocities in (
        cells.obstacle_velocities["body"]["x"],
        cells.wall_velocities_only["body"]["x"],
        cells.geometry_wall_vels["body"]["x"],
        cells.geometry_radius_dots["body"],
    ):
        assert velocities == pytest.approx(0.1, rel=1e-12)


FV_PISTON = (
    "case.discretization.spatial.grid=[16,16]",
    "++case.obstacles=[{kind: Box, enforcement: link_wall, control_id: piston, "
    "low: [0.0, 0.0], high: [0.25, 0.9375], "
    "wall: {type: solid_wall, reconstruction: grad}}]",
    "++case.runtime_control.tracks.face={type: linear, time: accepted_step, "
    "t0: 0, t1: 4, y0: 0.25, y1: 0.35}",
    "++case.runtime_control.bindings=[{track: face, "
    "target: geometry.piston.params.high.x}]",
)


def test_the_face_track_of_a_finite_volume_wall_box_moves_its_wall_and_gives_it_the_faces_speed() -> (
    None
):
    solver = fresh_solver_for("testing/finite_volume_2d_uniform", *FV_PISTON)
    walls = finite_volume_solver(solver).obstacles.walls
    box = bound_geometry(walls, Box)
    fields = uniform_fields(solver)
    assert solver.runtime_control is not None
    solid_before = present(walls).solid.clone()

    solver.runtime_control.step(solver, t=0.0, accepted_step=0, dt=0.1, fields=fields)
    solver.runtime_control.step(solver, t=0.1, accepted_step=2, dt=0.1, fields=fields)

    assert bool((present(walls).solid != solid_before).any())
    assert bool((present(walls).solid == box.mask).all())
    # a face that went from 0.25 to 0.30 in 0.1: 0.5 lengths per unit time
    assert float(
        present(present(walls).bound_obstacles[0].wall_velocity)[0]
    ) == pytest.approx(0.5)
    assert float(present(present(walls).bound_obstacles[0].wall_velocity)[1]) == 0.0


def test_the_center_a_control_drives_moves_a_finite_volume_wall_cylinder() -> None:
    solver = fresh_solver_for(
        "testing/finite_volume_2d_uniform",
        "case.discretization.spatial.grid=[16,16]",
        "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, control_id: body, "
        "center: [0.5, 0.5], radius: 0.15, "
        "wall: {type: solid_wall, reconstruction: grad}}]",
        "++case.runtime_control.tracks.x={type: linear, time: accepted_step, t0: 0, "
        "t1: 4, y0: 0.5, y1: 0.55}",
        "++case.runtime_control.bindings=[{track: x, target: obstacles.body.pose.center.x}]",
    )
    walls = finite_volume_solver(solver).obstacles.walls
    fields = uniform_fields(solver)
    assert solver.runtime_control is not None
    solid_before = present(walls).solid.clone()

    solver.runtime_control.step(solver, t=0.0, accepted_step=0, dt=0.1, fields=fields)
    solver.runtime_control.step(solver, t=0.1, accepted_step=4, dt=0.1, fields=fields)

    assert bool((present(walls).solid != solid_before).any())
    assert float(bound_geometry(walls, Cylinder).center[0]) == pytest.approx(8.3)
    assert float(
        present(present(walls).bound_obstacles[0].wall_velocity)[0]
    ) == pytest.approx(0.5)


def test_a_bare_wall_velocity_is_a_lid_that_slides_along_a_finite_volume_wall() -> None:
    """A velocity bound alone moves no cell: the wall carries it into the gas."""
    solver = fresh_solver_for("testing/finite_volume_2d_uniform", *FV_PISTON)
    plan = BindingApplyPlan(wall_velocities_only={"piston": {"x": 0.1}})
    walls = finite_volume_solver(solver).obstacles.walls
    assert walls is not None
    solid = walls.solid.clone()

    apply_binding_plan(solver, uniform_fields(solver), plan)

    assert torch.equal(walls.solid, solid)
    assert walls.bound_obstacles[0].wall_velocity is not None
    assert float(walls.bound_obstacles[0].wall_velocity[0]) == pytest.approx(0.1)


def test_a_wall_driven_in_centre_and_radius_in_one_step_keeps_the_speed_of_its_centre() -> (
    None
):
    """
    The two drives are applied one after the other; the wall velocity of the step is the
    one stated, whichever of them is applied last.

    A step that drives the wall without stating one leaves it at rest.
    """
    solver = fresh_solver_for("testing/finite_volume_2d_uniform", *FV_CYLINDER)
    obstacles = solver.obstacles
    assert obstacles is not None
    fields = uniform_fields(solver)
    center = obstacles.poses()["body"].center
    assert center is not None
    cell = solver.context.grid.case.dx

    apply_binding_plan(
        solver,
        fields,
        BindingApplyPlan(
            obstacle_centers={
                "body": {"x": (center[0] + 1.0 + 0.5) * cell}
            },  # a position from the corner
            obstacle_velocities={"body": {"x": 0.5}},
            geometry_params={"body": {"radius": 3.0 * cell}},
        ),
    )

    moved = obstacles.poses()["body"]
    assert moved.center == (center[0] + 1.0, center[1])
    assert moved.parameters == {"radius": pytest.approx(3.0)}
    assert moved.velocity == pytest.approx((0.5, 0.0))

    apply_binding_plan(
        solver,
        fields,
        BindingApplyPlan(geometry_params={"body": {"radius": 4.0 * cell}}),
    )

    resized = obstacles.poses()["body"]
    assert resized.parameters == {"radius": pytest.approx(4.0)}
    assert not resized.velocity or not any(resized.velocity)


def test_a_bare_wall_velocity_needs_the_fields_carrier() -> None:
    assert BindingApplyPlan(wall_velocities_only={"piston": {"x": 0.1}}).needs_fields


def test_a_bare_wall_velocity_binding_without_a_carrier_is_refused_by_the_engine() -> (
    None
):
    solver = fresh_solver_for(
        "testing/finite_volume_2d_uniform",
        *FV_PISTON[:-1],
        "++case.runtime_control.bindings=[{value: 0.1, "
        "target: obstacles.piston.pose.velocity.x}]",
    )
    assert solver.runtime_control is not None

    with pytest.raises(RuntimeError, match="require a Fields carrier"):
        solver.runtime_control.apply_bindings(
            solver, None, t=0.0, accepted_step=0, dt=0.1
        )
