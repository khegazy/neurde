# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Mesh obstacles (`neurde.obstacles.geometry.Mesh`): a watertight triangle mesh
voxelised onto the lattice, from one asset or one node of a scene."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from neurde.config.common.walls import WallConditionConfig
from neurde.io.rollout.geometry_metadata import recording_geometry_from_masks
from neurde.obstacles.geometry import (
    Airfoil,
    Box,
    Cylinder,
    Mask,
    Mesh,
    RigidWall,
    Sphere,
)
from neurde.obstacles.loader import load_obstacles
from neurde.obstacles.mesh_assets import file_sha256
from neurde.runtime.distributed.layout import DomainDecomposition
from tests.support.assertions import narrow
from tests.support.contexts import CPU64
from tests.support.fields import uniform_lbm_fields
from tests.support.obstacles import write_box_stl
from tests.support.recorders import open_recording, recorder_for
from tests.support.solvers import solver_for

DEVICE = torch.device("cpu")


def test_mesh_voxelizes_a_box_onto_a_3d_grid(tmp_path: Path) -> None:
    stl = write_box_stl(tmp_path / "box.stl")

    obstacle = Mesh(
        path=str(stl),
        spatial_grid=(20, 20, 20),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        translate=[10.0, 10.0, 10.0],
        scale=1.0,
    )

    assert obstacle.mask.dtype == torch.bool
    assert obstacle.mask.shape == (20, 20, 20)
    assert bool(obstacle.mask[10, 10, 10])
    assert obstacle.provenance["sha256"] == file_sha256(stl)
    assert obstacle.provenance["path"] == str(stl.resolve())


def _mesh_volume(path: Path, translate: list[float], scale: float = 10.0) -> int:
    """The number of cells of a mesh obstacle of 10 cells per asset unit."""
    return int(
        Mesh(
            path=str(path),
            spatial_grid=(50, 50, 50),
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
            translate=translate,
            scale=scale,
        ).mask.sum()
    )


def test_a_cube_mesh_holds_the_cells_whose_centre_is_inside_it(tmp_path: Path) -> None:
    cube = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    cube.apply_translation([0.5, 0.5, 0.5])
    path = tmp_path / "cube.stl"
    cube.export(path)

    for translate in ([20.0, 20.0, 20.0], [20.3, 20.7, 20.45], [20.5, 20.5, 20.5]):
        assert _mesh_volume(path, translate) == 1000


def test_a_tetrahedron_mesh_has_its_analytic_volume_on_average(tmp_path: Path) -> None:
    tetrahedron = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
    path = tmp_path / "tetrahedron.stl"
    tetrahedron.export(path)
    analytic = tetrahedron.volume * 10.0**3
    offsets = [0.125, 0.375, 0.625, 0.875]

    counts = [
        _mesh_volume(path, [20 + a, 20 + b, 20 + c])
        for a in offsets
        for b in offsets
        for c in offsets
    ]

    # One placement counts the cell centres of the body. Three faces of this body lie
    # on coordinate planes, so the count moves a lot with the offset of the body (from
    # 120 to 220 here). The mean over the offsets is the volume.
    assert sum(counts) / len(counts) == pytest.approx(analytic, rel=0.03)


def test_mesh_on_a_2d_grid_collapses_the_z_extent(tmp_path: Path) -> None:
    stl = write_box_stl(tmp_path / "box2d.stl")

    obstacle = Mesh(
        path=str(stl),
        spatial_grid=(20, 20),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        translate=[10.0, 10.0, 0.0],
    )

    assert obstacle.mask.shape == (20, 20)
    assert bool(obstacle.mask[10, 10])


def _open_triangle(path: Path) -> Path:
    mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    mesh.export(path)
    return path


@pytest.mark.parametrize(
    ("asset", "error", "match"),
    [
        pytest.param("open", ValueError, "watertight", id="not-watertight"),
        pytest.param("missing", FileNotFoundError, "nope", id="missing-file"),
    ],
)
def test_mesh_refuses_an_unusable_asset(
    tmp_path: Path, asset: str, error: type[Exception], match: str
) -> None:
    path = (
        _open_triangle(tmp_path / "open.stl")
        if asset == "open"
        else tmp_path / "nope.stl"
    )

    with pytest.raises(error, match=match):
        Mesh(
            path=str(path),
            spatial_grid=(8, 8, 8),
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
        )


@pytest.fixture
def two_obstacle_scene(tmp_path: Path) -> Path:
    """One GLB scene holding two boxes as nodes ``obstacle_a`` and ``obstacle_b``."""
    glb = tmp_path / "obstacles.glb"
    scene = trimesh.Scene()
    for name in ("obstacle_a", "obstacle_b"):
        scene.add_geometry(
            trimesh.creation.box(extents=[4.0, 4.0, 4.0]),
            node_name=name,
            geom_name=name,
        )
    scene.export(glb)
    return glb


def test_mesh_scene_node_is_selected_by_name(two_obstacle_scene: Path) -> None:
    obstacle = Mesh(
        path=str(two_obstacle_scene),
        spatial_grid=(40, 40),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        node="obstacle_a",
        translate=[10.0, 10.0, 0.0],
    )

    assert obstacle.provenance["node"] == "obstacle_a"


def test_each_scene_obstacle_is_placed_by_its_own_translate(
    two_obstacle_scene: Path,
) -> None:
    placed = {
        node: Mesh(
            path=str(two_obstacle_scene),
            spatial_grid=(40, 40),
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
            node=node,
            translate=[x, y, 0.0],
        )
        for node, (x, y) in {
            "obstacle_a": (10.0, 10.0),
            "obstacle_b": (30.0, 20.0),
        }.items()
    }

    assert bool(placed["obstacle_a"].mask[10, 10])
    assert bool(placed["obstacle_b"].mask[30, 20])
    assert not bool(placed["obstacle_a"].mask[30, 20])


def test_each_scene_obstacle_keeps_its_own_wall_condition(
    two_obstacle_scene: Path,
) -> None:
    obstacle = Mesh(
        path=str(two_obstacle_scene),
        spatial_grid=(40, 40),
        numeric=CPU64,
        node="obstacle_b",
        translate=[30.0, 20.0, 0.0],
        boundary_spec=WallConditionConfig(
            type="solid_wall",
            momentum="stationary_noslip",
            thermal="isothermal",
            wall_temperature=0.5,
        ),
    )

    assert obstacle.boundary_spec.wall_temperature == 0.5


def test_mesh_scene_refuses_a_node_it_does_not_hold(two_obstacle_scene: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        Mesh(
            path=str(two_obstacle_scene),
            spatial_grid=(40, 40),
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
            node="missing",
        )


def test_an_obstacle_is_computed_in_the_precision_it_is_given() -> None:
    """The geometry follows the run's precision; at the cell sizes a case states, the
    mask it draws does not depend on it (every shipped obstacle was checked)."""
    from neurde.context.numeric import Numeric
    from neurde.obstacles.geometry import Cylinder

    masks = {}
    for dtype in (torch.float32, torch.float64):
        obstacle = Cylinder(
            center=[40, 40],
            radius=17.5,
            spatial_grid=(80, 80),
            numeric=Numeric(dtype=dtype, device=DEVICE),
            boundary_spec=WallConditionConfig(),
        )
        assert obstacle.center.dtype == dtype
        masks[dtype] = obstacle.mask

    assert torch.equal(masks[torch.float32], masks[torch.float64])


def test_a_cylinder_authored_in_lengths_is_measured_in_cells() -> None:
    cells = Cylinder.in_cells(
        {"center": [0.4, 0.6], "radius": 0.12, "length": math.inf}, 0.01
    )

    # A position is from the corner of the box; the cell index grid has cell j at j.
    assert cells["center"] == [39.5, 59.5]
    assert cells["radius"] == pytest.approx(12.0, rel=1e-12)
    assert cells["length"] == math.inf


@pytest.mark.parametrize("cell_size", [0.01, 0.0125, 1.25, 0.3, 1 / 3])
def test_the_middle_of_a_cell_is_held_at_that_cell_not_a_rounding_error_off_it(
    cell_size: float,
) -> None:
    """A mask edge that lies on a cell centre falls on one side or the other of a
    position that is a ulp off, so the cell index comes back exactly."""
    for index in (0, 7, 100, 4999):
        cells = Cylinder.in_cells(
            {"center": [(index + 0.5) * cell_size] * 2, "radius": 1.0}, cell_size
        )

        assert cells["center"] == [index, index]


def test_a_corner_written_as_a_length_lands_on_the_cell_it_names() -> None:
    """`0.3 / 0.1` is `2.9999999999999996`; an index must not truncate to cell 2."""
    assert 0.3 / 0.1 < 3.0

    box = Box.in_cells({"low": [0.3, 0.1], "high": [0.7, 0.3]}, 0.1)
    wall = RigidWall.in_cells(
        {"axis": 0, "position": 0.3, "start": 0.1, "end": 0.7}, 0.1
    )

    assert box["low"] == [3, 1] and box["high"] == [7, 3]
    assert (wall["axis"], wall["position"], wall["start"], wall["end"]) == (0, 3, 1, 7)


def test_a_mesh_is_placed_and_sized_in_lengths() -> None:
    cells = Mesh.in_cells(
        {"path": "a.glb", "translate": [0.5, 0.25, 0.0], "scale": 0.1, "invert": True},
        0.05,
    )

    assert cells["translate"] == pytest.approx([10.0, 5.0, 0.0], rel=1e-12)
    assert cells["scale"] == pytest.approx(2.0, rel=1e-12)
    assert cells["path"] == "a.glb" and cells["invert"] is True


def test_the_obstacles_a_case_authors_are_the_same_in_any_cell_size() -> None:
    """The same cylinder, stated in a cell of 1 and in a cell of 0.01, is one mask."""

    def obstacle(scale: float) -> list[dict[str, object]]:
        return [
            {
                "kind": "Cylinder",
                "enforcement": "link_wall",
                "center": [20 * scale, 18 * scale],
                "radius": 6 * scale,
            }
        ]

    in_cells = load_obstacles(
        obstacle(1.0), spatial_grid=(40, 40), cell_size=1.0, numeric=CPU64
    )
    in_metres = load_obstacles(
        obstacle(0.01), spatial_grid=(40, 40), cell_size=0.01, numeric=CPU64
    )

    (a,), (b,) = in_cells.link_walls, in_metres.link_walls
    assert torch.equal(a.mask, b.mask)
    assert narrow(a, Cylinder).radius == pytest.approx(
        narrow(b, Cylinder).radius, rel=1e-12
    )


# ---- what an obstacle can be asked to do ---------------------------------------------------


def _cylinder(radius: float = 4.0) -> Cylinder:
    return Cylinder(
        center=[8.0, 8.0],
        radius=radius,
        spatial_grid=(16, 16),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
    )


def _box() -> Box:
    return Box(
        low=[2, 2],
        high=[6, 6],
        spatial_grid=(16, 16),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
    )


def test_a_cylinder_takes_a_new_radius_and_redraws_its_mask() -> None:
    obstacle = _cylinder(radius=4.0)
    before = int(obstacle.mask.sum())

    obstacle.apply_params({"radius": 2.0})

    assert obstacle.radius == 2.0
    assert int(obstacle.mask.sum()) < before
    assert bool(obstacle.mask[8, 8])
    assert not bool(obstacle.mask[8, 12])


def test_a_box_takes_one_component_of_a_corner() -> None:
    obstacle = _box()

    obstacle.apply_params({"high.x": 9, "low.y": 4})

    assert obstacle.high.tolist() == [9, 6]
    assert obstacle.low.tolist() == [2, 4]
    assert bool(obstacle.mask[9, 5]) and not bool(obstacle.mask[9, 3])


def test_an_obstacle_refuses_a_parameter_it_does_not_have() -> None:
    with pytest.raises(TypeError, match="Box does not support params.radius"):
        _box().apply_params({"radius": 2.0})
    with pytest.raises(TypeError, match="Cylinder does not support params.low"):
        _cylinder().apply_params({"low.x": 2})


def test_a_scalar_parameter_takes_no_component_and_a_corner_needs_one() -> None:
    with pytest.raises(ValueError, match="radius is scalar"):
        _cylinder().apply_params({"radius.x": 2.0})
    with pytest.raises(ValueError, match="requires a component"):
        _box().apply_params({"low": 2})


def test_an_obstacle_is_spun_about_its_centre_of_mass_or_its_middle() -> None:
    assert _cylinder().rotation_center().tolist() == [8.0, 8.0]
    assert _box().rotation_center().tolist() == [4.0, 4.0]


def test_a_mesh_is_spun_about_the_centre_of_its_solid_cells(tmp_path: Path) -> None:
    obstacle = Mesh(
        path=str(write_box_stl(tmp_path / "box.stl")),
        spatial_grid=(20, 20, 20),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        translate=[10.0, 10.0, 10.0],
    )

    centre = obstacle.rotation_center()

    cells = torch.nonzero(obstacle.mask).to(torch.float64)
    torch.testing.assert_close(centre, cells.mean(dim=0))


def test_a_thin_wall_cannot_spin() -> None:
    wall = RigidWall(
        axis=0,
        position=5,
        start=0,
        end=8,
        spatial_grid=(16, 16),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
    )

    with pytest.raises(TypeError, match="RigidWall"):
        wall.rotation_center()


def test_the_characteristic_radius_of_a_cylinder_is_its_radius() -> None:
    disk = Cylinder([20.0, 20.0], 7.3, (40, 40), CPU64, WallConditionConfig())

    assert disk.characteristic_radius == 7.3


def test_the_characteristic_radius_of_an_airfoil_is_half_its_chord() -> None:
    section = Airfoil("0012", 31.0, [5.0, 20.0], (80, 40), CPU64, WallConditionConfig())

    assert section.characteristic_radius == 15.5


def test_the_characteristic_radius_of_another_shape_is_half_the_larger_extent() -> None:
    """A box of 9 by 5 cells has a bounding box 9 cells long, so its radius is 4.5."""
    box = Box([4, 6], [12, 10], (30, 30), CPU64, WallConditionConfig())

    assert box.characteristic_radius == 4.5


def test_an_obstacle_without_a_solid_cell_has_no_characteristic_radius() -> None:
    box = Box([4, 6], [12, 10], (30, 30), CPU64, WallConditionConfig())
    box.mask = torch.zeros_like(box.mask)

    with pytest.raises(ValueError, match="empty mask"):
        _ = box.characteristic_radius


def eroded(mask: np.ndarray, k: int) -> np.ndarray:
    """A cell stays solid if every cell of the grid within *k* cells of it on each axis
    is solid."""
    out = np.zeros_like(mask)
    for index in np.ndindex(mask.shape):
        window = tuple(slice(max(i - k, 0), i + k + 1) for i in index)
        out[index] = mask[window].all()
    return out


@pytest.mark.parametrize("shrink", [0.0, 1.0, 2.5])
def test_the_interior_of_a_disk_is_the_cells_within_the_shrunk_radius(shrink) -> None:
    centre, radius, grid = (19.3, 20.6), 9.4, (40, 40)
    disk = Cylinder(centre, radius, grid, CPU64, WallConditionConfig())
    xs, ys = np.meshgrid(*(np.arange(n) for n in grid), indexing="ij")
    expected = np.hypot(xs - centre[0], ys - centre[1]) <= radius - shrink

    interior = disk.interior_mask(shrink)

    assert int(interior.sum()) > 20
    np.testing.assert_array_equal(interior.numpy(), expected)


def test_the_interior_of_a_finite_cylinder_moves_its_end_caps_in() -> None:
    """
    A cylinder of length 6 about z = 6 holds the layers 3 to 9.

    A shrink of 1 keeps 4 to 8.
    """
    body = Cylinder(
        (15.0, 15.0, 6.0), 7.0, (30, 30, 12), CPU64, WallConditionConfig(), length=6.0
    )

    interior = body.interior_mask(1.0)

    assert body.mask.any(dim=(0, 1)).nonzero().flatten().tolist() == [
        3,
        4,
        5,
        6,
        7,
        8,
        9,
    ]
    assert interior.any(dim=(0, 1)).nonzero().flatten().tolist() == [4, 5, 6, 7, 8]
    assert interior.shape == body.mask.shape


def test_the_interior_of_a_sphere_is_the_cells_within_the_shrunk_radius() -> None:
    centre, radius, grid = (12.4, 11.9, 10.7), 6.3, (26, 24, 22)
    ball = Sphere(centre, radius, grid, CPU64, WallConditionConfig())
    axes = np.meshgrid(*(np.arange(n) for n in grid), indexing="ij")
    distance = np.sqrt(sum((x - c) ** 2 for x, c in zip(axes, centre, strict=True)))

    for shrink in (0.0, 1.0, 2.0, 7.0):
        np.testing.assert_array_equal(
            ball.interior_mask(shrink).numpy(), distance <= radius - shrink
        )


@pytest.mark.parametrize("grid", [(12, 12), (8, 8, 8)])
def test_the_interior_of_a_box_moves_every_face_in(grid) -> None:
    box = Box([2] * len(grid), [5] * len(grid), grid, CPU64, WallConditionConfig())

    assert torch.equal(box.interior_mask(0.0), box.mask)
    assert box.interior_mask(1.0).shape == grid
    assert int(box.interior_mask(1.0).sum()) == 2 ** len(grid)
    assert int(box.interior_mask(2.0).sum()) == 0


@pytest.mark.parametrize("shrink", [-1.0, 0.0])
def test_a_shrink_of_nothing_leaves_the_mask_as_it_is(shrink) -> None:
    section = Airfoil(
        "0012", 30.0, [10.0, 20.0], (60, 40), CPU64, WallConditionConfig()
    )

    assert torch.equal(section.interior_mask(shrink), section.mask)


@pytest.mark.parametrize(("shrink", "cells"), [(0.5, 1), (1.0, 1), (2.5, 2)])
def test_the_interior_of_a_section_is_its_mask_eroded_by_whole_cells(
    shrink, cells
) -> None:
    """An obstacle with no analytic surface erodes its mask: a cell stays if its neighbours are solid."""
    section = Airfoil(
        "0012", 40.0, [10.0, 20.0], (60, 40), CPU64, WallConditionConfig()
    )

    interior = section.interior_mask(shrink)

    expected = eroded(section.mask.numpy(), cells)
    assert int(expected.sum()) > 0
    assert int(expected.sum()) < int(section.mask.sum())
    np.testing.assert_array_equal(interior.numpy(), expected)


def test_the_interior_of_a_3d_section_is_its_mask_eroded() -> None:
    section = Airfoil(
        "0030",
        26.0,
        [4.0, 10.0, 6.0],
        (36, 20, 12),
        CPU64,
        WallConditionConfig(),
        span=8.0,
    )

    interior = section.interior_mask(1.0)

    assert int(interior.sum()) > 0
    np.testing.assert_array_equal(interior.numpy(), eroded(section.mask.numpy(), 1))


GRID = (6, 5)


def _recorded_rollout(tmp_path: Path, backend: str, solid: np.ndarray) -> Path:
    """A rollout of either backend whose stored geometry has the *solid* mask."""
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid={list(GRID)}"
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": backend})
    suffix = "bp" if backend == "adios2" else "h5"
    path = open_recording(
        solver,
        recorder,
        fields,
        path=tmp_path / f"geometry.{suffix}",
        pred_length=1,
        geometry=recording_geometry_from_masks(solid=solid),
    )
    recorder.record_results(1, solver.payload_for_file(fields.for_recording()), 1)
    recorder.merge_save_results()
    return path


def _solid() -> np.ndarray:
    solid = np.zeros(GRID, dtype=np.uint8)
    solid[2:4, 1:3] = 1
    return solid


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_mask_is_the_solid_cells_a_rollout_stored(
    tmp_path: Path, backend: str
) -> None:
    solid = _solid()
    path = _recorded_rollout(tmp_path, backend, solid)

    obstacle = Mask(
        path=str(path),
        spatial_grid=GRID,
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
    )

    assert torch.equal(obstacle.mask, torch.from_numpy(solid.astype(bool)))
    inverted = Mask(
        path=str(path),
        spatial_grid=GRID,
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        invert=True,
    )
    assert torch.equal(inverted.mask, ~obstacle.mask)


def test_a_mask_of_another_shape_than_the_grid_is_refused(tmp_path: Path) -> None:
    path = _recorded_rollout(tmp_path, "hdf5", _solid())

    with pytest.raises(ValueError, match=r"shape \(6, 5\).*\(12, 10\)"):
        Mask(
            path=str(path),
            spatial_grid=(12, 10),
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
        )


def test_a_mask_names_what_is_missing(tmp_path: Path) -> None:
    path = _recorded_rollout(tmp_path, "hdf5", _solid())

    with pytest.raises(ValueError, match="unknown geometry mask 'walls'"):
        Mask(
            path=str(path),
            spatial_grid=GRID,
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
            mask="walls",
        )
    with pytest.raises(FileNotFoundError, match="nowhere.h5"):
        Mask(
            path=str(tmp_path / "nowhere.h5"),
            spatial_grid=GRID,
            numeric=CPU64,
            boundary_spec=WallConditionConfig(),
        )


def test_a_mask_obstacle_is_authored_as_a_link_wall_by_kind(tmp_path: Path) -> None:
    solid = _solid()
    path = _recorded_rollout(tmp_path, "hdf5", solid)

    loaded = load_obstacles(
        [{"kind": "Mask", "enforcement": "link_wall", "path": str(path)}],
        spatial_grid=GRID,
        cell_size=1.0,
        numeric=CPU64,
    )

    assert loaded.link_walls is not None
    [obstacle] = loaded.link_walls
    assert isinstance(obstacle, Mask)
    assert torch.equal(obstacle.mask, torch.from_numpy(solid.astype(bool)))


def _cylinder_at(center: list[float]) -> Cylinder:
    return Cylinder(
        center=center,
        radius=3.0,
        spatial_grid=(16, 8),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
    )


def test_an_obstacle_is_cut_to_the_brick_of_the_rank_that_holds_part_of_it() -> None:
    from tests.support.contexts import sharded_domain

    obstacle = _cylinder_at([10.0, 4.0])
    whole = obstacle.mask.clone()
    domain = sharded_domain((16, 8), mesh_shape=(2, 1), rank=1)

    assert obstacle.localize(domain)

    assert domain.global_start == (8, 0)
    assert obstacle.spatial_grid == (8, 8)
    assert torch.equal(obstacle.mask, whole[8:])
    assert obstacle.center.tolist() == [2.0, 4.0]


def test_an_obstacle_already_cut_is_left_where_it_is() -> None:
    from tests.support.contexts import sharded_domain

    obstacle = _cylinder_at([10.0, 4.0])
    domain = sharded_domain((16, 8), mesh_shape=(2, 1), rank=1)
    obstacle.localize(domain)
    cut = obstacle.mask.clone()

    assert not obstacle.localize(domain)

    assert torch.equal(obstacle.mask, cut)
    assert obstacle.center.tolist() == [2.0, 4.0]


def test_an_obstacle_is_not_cut_on_a_grid_that_is_not_decomposed() -> None:
    obstacle = _cylinder_at([10.0, 4.0])
    whole = obstacle.mask.clone()

    assert not obstacle.localize(DomainDecomposition.disabled(global_grid=(16, 8)))

    assert torch.equal(obstacle.mask, whole)
    assert obstacle.center.tolist() == [10.0, 4.0]
