# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The obstacles of a run (`neurde/solver/base/obstacles.py`): one handle for the link
walls and the continuum-IBM obstacles of a case, whichever family steps them."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.fields import Fields
from neurde.obstacles.geometry import Cylinder, Mesh, PosedObstacle
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.obstacles.pose import ObstaclePose
from neurde.solver.base.obstacles import Obstacles
from tests.support.fields import uniform_fields
from tests.support.solvers import fresh_solver_for

LINK_WALL_LBM = "flow_around_objects/cylinder"
LINK_WALL_FINITE_VOLUME = "flow_around_objects/cylinder_dugks"
IBM_MESH_LBM = "ibm/cylinder_mesh"
IBM_FINITE_VOLUME = "ibm/cylinder_finite_volume"


@pytest.mark.parametrize(
    ("case", "kinds"),
    [
        pytest.param(LINK_WALL_LBM, [Cylinder], id="link walls on the lattice"),
        pytest.param(LINK_WALL_FINITE_VOLUME, [Cylinder], id="ghost walls"),
        pytest.param(IBM_MESH_LBM, [Mesh], id="markers on the lattice"),
        pytest.param(IBM_FINITE_VOLUME, [Cylinder], id="markers on the finite-volume"),
        pytest.param("sod/default", [], id="no obstacles"),
    ],
)
def test_the_geometries_of_a_run_are_those_of_every_obstacle(
    case: str, kinds: list[type]
) -> None:
    obstacles = fresh_solver_for(case).obstacles

    assert obstacles is not None
    assert [type(geometry) for geometry in obstacles.geometries()] == kinds


@pytest.mark.parametrize(
    ("case", "walls", "immersed"),
    [
        pytest.param(LINK_WALL_LBM, True, False, id="lattice link walls"),
        pytest.param(LINK_WALL_FINITE_VOLUME, True, False, id="ghost walls"),
        pytest.param(IBM_MESH_LBM, False, True, id="lattice markers"),
        pytest.param(IBM_FINITE_VOLUME, False, True, id="finite-volume markers"),
    ],
)
def test_an_obstacle_is_enforced_by_walls_or_by_markers_by_how_the_case_says(
    case: str, walls: bool, immersed: bool
) -> None:
    obstacles = fresh_solver_for(case).obstacles

    assert obstacles is not None
    assert (obstacles.walls is not None, obstacles.immersed is not None) == (
        walls,
        immersed,
    )


@pytest.mark.parametrize(
    "case", [LINK_WALL_LBM, LINK_WALL_FINITE_VOLUME, IBM_MESH_LBM, IBM_FINITE_VOLUME]
)
def test_a_rollout_file_is_told_of_every_obstacle_not_only_the_link_walls(
    case: str,
) -> None:
    """The geometry a file records (a Mesh's provenance, say) is read off the obstacles
    of the run, so a marker obstacle and a finite-volume wall are recorded like a
    lattice's."""
    solver = fresh_solver_for(case)

    recorded = solver.file_obstacles()

    assert solver.obstacles is not None
    assert recorded == solver.obstacles.geometries()
    assert recorded


def test_poses_are_the_link_wall_obstacles_where_a_checkpoint_keeps_them() -> None:
    solver = fresh_solver_for("motion/projectile_tube")
    obstacles = solver.obstacles
    assert obstacles is not None

    poses = obstacles.poses()

    assert set(poses) == {"bullet"}
    assert poses["bullet"].center is not None
    assert (
        ObstaclePose.from_checkpoint(poses["bullet"].to_checkpoint()) == poses["bullet"]
    )


LINK_WALL_CYLINDER = (
    "case.discretization.spatial.grid=[16,16]",
    "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, "
    "control_id: body, center: [0.5, 0.5], radius: 0.15, "
    "wall: {type: solid_wall, reconstruction: grad}}]",
)
"""A finite-volume box with a link-wall cylinder."""


def test_what_a_control_drove_on_a_link_wall_survives_a_move_and_a_restore() -> None:
    case = "testing/finite_volume_2d_uniform"
    solver = fresh_solver_for(case, *LINK_WALL_CYLINDER)
    obstacles = solver.obstacles
    assert obstacles is not None
    fields = uniform_fields(solver)
    obstacles.apply_geometry_params(
        fields,
        updates={"body": {"radius": 3.0}},
        velocities=None,
        radius_dots=None,
    )
    center = obstacles.poses()["body"].center
    assert center is not None

    # moving the centre builds the walls again: the radius the control set stays
    obstacles.apply_poses(
        fields,
        centers={"body": {"x": center[0] + 1.0}},
        velocities={"body": {"x": 0.02}},
    )
    poses = obstacles.poses()

    assert poses["body"].parameters == {"radius": 3.0}
    assert poses["body"].center == (center[0] + 1.0, center[1])
    assert poses["body"].velocity == pytest.approx((0.02, 0.0))

    restored = fresh_solver_for(case, *LINK_WALL_CYLINDER)
    assert restored.obstacles is not None
    restored.obstacles.restore(uniform_fields(restored), poses)

    assert restored.obstacles.poses() == poses


MARKER_CASES = [
    pytest.param("ibm/cylinder_stationary", id="lattice"),
    pytest.param(IBM_FINITE_VOLUME, id="finite-volume"),
]


def _marker_obstacle(case: str) -> tuple[Obstacles[Any, Any], ContinuumIBMObstacle]:
    obstacles = fresh_solver_for(case).obstacles
    assert obstacles is not None and obstacles.immersed is not None
    return obstacles, obstacles.immersed.obstacles[0]


def _posed(obstacle: ContinuumIBMObstacle) -> PosedObstacle:
    assert isinstance(obstacle.geometry, PosedObstacle)
    return obstacle.geometry


def _markers(obstacle: ContinuumIBMObstacle) -> torch.Tensor:
    assert obstacle.positions is not None
    return obstacle.positions


def _velocity(obstacle: ContinuumIBMObstacle) -> list[float]:
    assert obstacle.wall_velocity is not None
    return obstacle.wall_velocity.tolist()


@pytest.mark.parametrize("case", MARKER_CASES)
def test_a_pose_binding_moves_a_marker_obstacle_and_its_markers(case: str) -> None:
    obstacles, obstacle = _marker_obstacle(case)
    center, markers = _posed(obstacle).center.clone(), _markers(obstacle).clone()
    shift = torch.zeros_like(markers[0])
    shift[0] = 2.0

    obstacles.apply_poses(
        Fields.ephemeral(),
        centers={"body": {"x": float(center[0]) + 2.0}},
        velocities={"body": {"x": 0.25}},
    )

    torch.testing.assert_close(_posed(obstacle).center - center, shift.to(center))
    torch.testing.assert_close(_markers(obstacle) - markers, shift.expand_as(markers))
    assert _velocity(obstacle) == pytest.approx([0.25, 0.0])


@pytest.mark.parametrize("case", MARKER_CASES)
def test_a_velocity_binding_slides_the_markers_without_moving_the_obstacle(
    case: str,
) -> None:
    obstacles, obstacle = _marker_obstacle(case)
    center = _posed(obstacle).center.clone()

    obstacles.apply_wall_velocities(Fields.ephemeral(), {"body": {"y": -0.1}})

    assert torch.equal(_posed(obstacle).center, center)
    assert _velocity(obstacle) == pytest.approx([0.0, -0.1])


@pytest.mark.parametrize("case", MARKER_CASES)
def test_a_marker_obstacle_is_restored_where_a_checkpoint_had_it(case: str) -> None:
    moved, obstacle = _marker_obstacle(case)
    moved.apply_poses(
        Fields.ephemeral(),
        centers={"body": {"x": float(_posed(obstacle).center[0]) + 3.0}},
        velocities={"body": {"x": 0.2}},
    )
    moved.apply_geometry_params(
        Fields.ephemeral(),
        updates={"body": {"radius": 7.0}},
        velocities=None,
        radius_dots=None,
    )
    poses = moved.poses()

    restored, fresh = _marker_obstacle(case)
    restored.restore(Fields.ephemeral(), poses)

    assert poses["body"].parameters == {"radius": 7.0}
    torch.testing.assert_close(_posed(fresh).center, _posed(obstacle).center)
    assert float(_posed(fresh).radius) == 7.0
    torch.testing.assert_close(_markers(fresh), _markers(obstacle))
    assert _velocity(fresh) == pytest.approx([0.2, 0.0])


def test_an_obstacle_with_no_center_cannot_be_given_a_pose() -> None:
    obstacles = fresh_solver_for(IBM_MESH_LBM).obstacles
    assert obstacles is not None

    with pytest.raises(TypeError, match="does not support pose.center"):
        obstacles.apply_poses(
            Fields.ephemeral(), centers={"body": {"x": 3.0}}, velocities=None
        )


def test_a_pose_binding_for_an_obstacle_a_marker_only_run_does_not_have_is_refused() -> (
    None
):
    obstacles = fresh_solver_for(IBM_MESH_LBM).obstacles
    assert obstacles is not None

    with pytest.raises(TypeError, match="link-wall obstacles"):
        obstacles.apply_poses(
            Fields.ephemeral(), centers={"nothing": {"x": 3.0}}, velocities=None
        )
