# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a link meets the wall: `BaseObstacle.link_fractions` and the kernels of
`neurde.obstacles.crossing`.

The oracles do not read the code under test. They are the fractions of a square, which
follow from its edges, the closed form of a circle, and a search along each link for the
first point inside the solid, by scan and bisection (`tests.support.obstacles.first_inside`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
from matplotlib.path import Path as PolygonPath
from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.crossing import (
    ball_crossing,
    extrusion_fractions,
    polygon_crossing,
)
from neurde.obstacles.geometry import Airfoil, Box, Cylinder, Mesh, RigidWall, Sphere
from neurde.solver.lbm.boundaries.walls.links import extract_fluid_solid_links
from tests.support.contexts import CPU64, sharded_domain
from tests.support.obstacles import first_inside, link_vectors, write_box_stl
from tests.support.physics import lattice

WALL = WallConditionConfig(type="solid_wall")
D2Q9 = lattice("D2Q9").integer_links
D3Q27 = lattice("D3Q27").integer_links
ASSET = Path("simulations/flow_around_objects/assets/cylinder_prism.glb").resolve()
MESH_CONTAINS_TOLERANCE = 1e-4
"""
The agreement of a scan of `Trimesh.contains` with the first ray hit, in link fractions.

The scan is the oracle, and it carries the ray tolerance of ``contains``: the two differ
by up to 1.1e-5 on the ball below.
"""


def airfoil(grid, chord, edge, naca="0012", **kwargs) -> Airfoil:
    return Airfoil(naca, chord, edge, grid, CPU64, WALL, **kwargs)


def solid_of(inside, grid) -> torch.Tensor:
    """The mask of the cells whose centres *inside* accepts, on a 2-D grid."""
    xs, ys = np.meshgrid(*(np.arange(n) for n in grid), indexing="ij")
    return torch.as_tensor(
        inside(np.column_stack([xs.ravel(), ys.ravel()])).reshape(grid)
    )


def polygon_fractions(nodes, steps, outline) -> torch.Tensor:
    """The fractions of the links of a polygon prism with no end caps, by the
    kernels."""
    polygon = PolygonPath(outline)
    return extrusion_fractions(
        polygon_crossing(nodes, steps, torch.as_tensor(outline)),
        nodes,
        steps,
        lambda xy: torch.as_tensor(polygon.contains_points(xy.numpy())),
        None,
    )


def oracle_fractions(inside, nodes, steps, samples=4001) -> np.ndarray:
    """The first crossing of each link by scan, with ``0.5`` for a link that meets
    none."""
    found = np.array(
        [
            first_inside(inside, node, step, samples)
            for node, step in zip(nodes.numpy(), steps.numpy(), strict=True)
        ]
    )
    return np.where(np.isfinite(found), found, 0.5)


# ---------------------------------------------------------------- polygon kernels


def test_the_links_of_a_square_are_cut_where_its_edges_are() -> None:
    """The edges at x = 10.3, 20.7 and y = 7.4, 13.6 cut the axis links at known
    fractions."""
    grid = (30, 20)
    outline = np.array([[10.3, 7.4], [20.7, 7.4], [20.7, 13.6], [10.3, 13.6]])
    solid = solid_of(PolygonPath(outline).contains_points, grid)
    links = extract_fluid_solid_links(solid, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)

    q = polygon_fractions(nodes, step, outline).numpy()

    n, s = nodes.numpy(), step.numpy()
    axis = (s != 0).sum(axis=1) == 1
    expected = np.where(
        s[:, 0] == 1,
        10.3 - n[:, 0],
        np.where(
            s[:, 0] == -1,
            n[:, 0] - 20.7,
            np.where(s[:, 1] == 1, 7.4 - n[:, 1], n[:, 1] - 13.6),
        ),
    )
    assert int(axis.sum()) > 0
    np.testing.assert_allclose(q[axis], expected[axis], atol=1e-12)
    assert q.min() > 0.0
    assert q.max() <= 1.0


@pytest.mark.parametrize("radius", [6.0, 11.37])
def test_the_polygon_of_a_circle_gives_the_fractions_of_a_cylinder(radius) -> None:
    """A polygon with M vertices lies inside its circle by at most ``R pi^2 / (2
    M^2)``."""
    grid, centre = (48, 48), [23.4, 24.2]
    vertices = 6000
    angle = np.linspace(0.0, 2 * np.pi, vertices, endpoint=False)
    outline = np.column_stack(
        [centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)]
    )
    disk = Cylinder(centre, radius, grid, CPU64, WALL)
    links = extract_fluid_solid_links(disk.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)

    q = polygon_fractions(nodes, step, outline)

    bound = radius * math.pi**2 / (2 * vertices**2)
    assert links.n_links > 40
    assert (
        float((q - disk.link_fractions(nodes, step)).abs().max()) < 10 * bound + 1e-12
    )
    assert bool((q < 0.5).any() and (q > 0.5).any())


def test_a_wall_behind_the_fluid_node_does_not_cut_the_link() -> None:
    """A node in a slot of one cell has a wall ahead at 0.6 and a wall behind at
    -0.6."""
    grid = (30, 30)
    outline = np.array(
        [
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [15.6, 20.0],
            [15.6, 12.0],
            [14.4, 12.0],
            [14.4, 20.0],
            [10.0, 20.0],
        ]
    )
    links = extract_fluid_solid_links(
        solid_of(PolygonPath(outline).contains_points, grid), D2Q9, periodic=False
    )
    nodes, step = link_vectors(links, D2Q9, grid)

    q = polygon_fractions(nodes, step, outline).numpy()

    n, s = nodes.numpy(), step.numpy()
    in_slot = (n[:, 0] == 15) & (n[:, 1] > 12) & (s[:, 1] == 0)
    assert int(in_slot.sum()) > 0
    np.testing.assert_allclose(q[in_slot], 0.6, atol=1e-12)


def test_a_cleared_cell_whose_link_leaves_the_polygon_is_halfway() -> None:
    """
    A fluid cell inside the polygon has no wall to measure, even if its link crosses
    one.

    The slot between x = 14.2 and 14.8 separates the cells 14 and 15, both inside the
    polygon. The cell 14 is fluid and its link toward 15 leaves the polygon at 0.2.
    """
    grid = (30, 30)
    outline = np.array(
        [
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [14.8, 20.0],
            [14.8, 12.0],
            [14.2, 12.0],
            [14.2, 20.0],
            [10.0, 20.0],
        ]
    )
    solid = solid_of(PolygonPath(outline).contains_points, grid)
    solid[14, 16] = False
    links = extract_fluid_solid_links(solid, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)

    q = polygon_fractions(nodes, step, outline).numpy()

    n, s = nodes.numpy(), step.numpy()
    cleared = (n[:, 0] == 14) & (n[:, 1] == 16) & (s[:, 0] == 1) & (s[:, 1] == 0)
    assert int(cleared.sum()) == 1
    assert float(q[cleared][0]) == 0.5


def test_a_link_that_meets_no_surface_is_halfway() -> None:
    """An outline far from every link is met by none of them."""
    body = airfoil((60, 40), 30, [14.0, 20.0])
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, (60, 40))
    far = np.array([[100.0, 100.0], [110.0, 100.0], [110.0, 110.0], [100.0, 110.0]])

    q = polygon_fractions(nodes, step, far)

    assert links.n_links > 0
    assert bool((q == 0.5).all())


# ---------------------------------------------------------------- the kernels


def vectors(*rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float64)


def test_a_link_meets_a_circle_at_the_first_root_inside_the_link() -> None:
    """From (0, 0.6) along x by 4, the circle of radius 1 about (2, 0) is met at x = 1.2
    and x = 2.8."""
    t = ball_crossing(
        vectors([0.0, 0.6]), vectors([4.0, 0.0]), vectors([2.0, 0.0])[0], 1.0
    )

    assert float(t) == pytest.approx(0.3, abs=1e-14)


@pytest.mark.parametrize(
    ("node", "step", "why"),
    [
        ([0.0, 0.0], [1.0, 0.0], "the link stops short of the circle"),
        ([6.0, 0.0], [1.0, 0.0], "the circle is behind the node"),
        ([4.0, 0.0], [1.0, 0.0], "the node is on the circle and moves away"),
        (
            [0.0, 2.0],
            [4.0, 0.0],
            "the line passes the circle and its closest approach is on the link",
        ),
    ],
)
def test_a_link_that_does_not_reach_a_circle_meets_nothing(node, step, why) -> None:
    t = ball_crossing(vectors(node), vectors(step), vectors([3.0, 0.0])[0], 1.0)

    assert math.isinf(float(t)), why


def test_a_link_along_the_axis_of_a_cylinder_meets_no_lateral_wall() -> None:
    t = ball_crossing(
        vectors([5.0, 5.0, 0.0]),
        vectors([0.0, 0.0, 1.0]),
        vectors([5.0, 5.0])[0],
        3.0,
    )

    assert math.isinf(float(t))


def test_a_link_meets_an_edge_of_a_polygon_inside_the_link() -> None:
    square = torch.tensor(
        [[0.5, -1.0], [1.5, -1.0], [1.5, 1.0], [0.5, 1.0]], dtype=torch.float64
    )

    t = polygon_crossing(vectors([0.0, 0.0]), vectors([1.0, 0.0]), square)

    assert float(t) == pytest.approx(0.5, abs=1e-14)


@pytest.mark.parametrize(
    ("node", "step", "why"),
    [
        ([-1.0, 0.0], [1.0, 0.0], "the link stops short of the square"),
        ([3.0, 0.0], [1.0, 0.0], "the square is behind the node"),
        ([0.0, 3.0], [1.0, 0.0], "the line passes the square"),
    ],
)
def test_a_link_that_does_not_reach_a_polygon_meets_nothing(node, step, why) -> None:
    square = torch.tensor(
        [[0.5, -1.0], [1.5, -1.0], [1.5, 1.0], [0.5, 1.0]], dtype=torch.float64
    )

    t = polygon_crossing(vectors(node), vectors(step), square)

    assert math.isinf(float(t)), why


def test_a_link_parallel_to_an_edge_does_not_meet_it() -> None:
    """The short edge (0.3, -0.5) to (0.4, -0.5) is parallel to a link along x at y =
    0."""
    sliver = torch.tensor([[0.3, -0.5], [0.4, -0.5], [0.35, -0.9]], dtype=torch.float64)

    t = polygon_crossing(vectors([0.0, 0.0]), vectors([1.0, 0.0]), sliver)

    assert math.isinf(float(t))


def everywhere(xy: torch.Tensor) -> torch.Tensor:
    return torch.ones(len(xy), dtype=torch.bool)


@pytest.mark.parametrize(
    ("height", "rise", "expected"),
    [
        (-1.8, 1.0, 0.8),
        (-3.0, 1.0, 0.5),
        (-1.5, -1.0, 0.5),
        (1.8, -1.0, 0.8),
    ],
)
def test_a_link_meets_an_end_cap_only_inside_its_length_and_ahead_of_the_node(
    height, rise, expected
) -> None:
    """
    The caps are at z = -1 and z = 1.

    A link that stops short or leaves them is halfway.
    """
    nodes, steps = vectors([0.0, 0.0, height]), vectors([0.0, 0.0, rise])

    q = extrusion_fractions(
        torch.full((1,), math.inf, dtype=torch.float64),
        nodes,
        steps,
        everywhere,
        (0.0, 1.0),
    )

    assert float(q) == pytest.approx(expected, abs=1e-14)


# ---------------------------------------------------------------- an airfoil


@pytest.mark.parametrize(
    ("naca", "angle", "edge"),
    [
        ("0012", 0.0, [40.0, 50.0]),
        ("2412", 8.0, [40.3, 50.2]),
        ("23012", -15.0, [38.7, 49.6]),
        ("0012-64", 5.0, [41.0, 50.5]),
    ],
)
def test_the_fractions_of_an_airfoil_are_the_first_crossing_of_the_link(
    naca, angle, edge
) -> None:
    grid = (160, 100)
    body = airfoil(grid, 60, edge, naca, angle_of_attack_deg=angle)
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)
    inside = PolygonPath(body.outline()).contains_points

    q = body.link_fractions(nodes, step).numpy()

    buried = inside(nodes.numpy())
    oracle = oracle_fractions(inside, nodes, step)
    cut = ~buried
    assert int(cut.sum()) > 0.9 * links.n_links
    np.testing.assert_allclose(q[cut], oracle[cut], atol=2e-4)
    assert q.min() > 0.0
    assert q.max() <= 1.0
    assert bool((q < 0.5).any() and (q > 0.5).any())


def test_a_link_from_a_cell_the_cleanup_cleared_is_halfway() -> None:
    """A cleared trailing-edge cell is inside the polygon and fluid: its links have no wall."""
    grid = (200, 120)
    body = airfoil(grid, 80, [50.0, 60.0], "0006")
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)
    buried = torch.as_tensor(PolygonPath(body.outline()).contains_points(nodes.numpy()))

    q = body.link_fractions(nodes, step)

    assert int(buried.sum()) > 0
    assert bool((q[buried] == 0.5).all())
    assert bool((q[~buried] != 0.5).any())


def fractions_by_global_link(body, units, grid) -> dict[tuple[int, ...], float]:
    """The fraction of each link of *body*, keyed by the global cell and the
    direction."""
    links = extract_fluid_solid_links(body.mask, units, periodic=False)
    nodes, step = link_vectors(links, units, grid)
    origin = body.lattice_origin
    return {
        (*(int(x) + o for x, o in zip(node, origin, strict=True)), int(d)): float(v)
        for node, d, v in zip(
            nodes.tolist(),
            links.direction.tolist(),
            body.link_fractions(nodes, step),
            strict=True,
        )
    }


def test_the_fractions_of_an_airfoil_on_a_brick_are_those_of_its_global_links() -> None:
    """The airfoil adds the origin of its brick, so a brick link has the fraction of the
    whole."""
    grid = (160, 100)
    whole = airfoil(grid, 60, [60.3, 50.2], "2412", angle_of_attack_deg=5.0)
    brick = airfoil(grid, 60, [60.3, 50.2], "2412", angle_of_attack_deg=5.0)
    brick.localize(sharded_domain(grid, mesh_shape=(2, 1), rank=1))

    on_brick = fractions_by_global_link(brick, D2Q9, brick.spatial_grid)
    on_whole = fractions_by_global_link(whole, D2Q9, grid)

    shared = on_brick.keys() & on_whole.keys()
    assert brick.lattice_origin == (80, 0)
    assert len(on_brick) > 20
    assert len(shared) > 0.8 * len(on_brick)
    for key in shared:
        assert on_brick[key] == pytest.approx(on_whole[key], abs=1e-12)


def test_the_fractions_of_a_mesh_on_a_brick_are_those_of_its_global_links(
    tmp_path: Path,
) -> None:
    stl = tmp_path / "ball.stl"
    trimesh.creation.icosphere(subdivisions=2, radius=5.0).export(stl)
    grid = (28, 28, 28)
    whole = Mesh(str(stl), grid, CPU64, WALL, translate=[17.3, 13.8, 14.4])
    brick = Mesh(str(stl), grid, CPU64, WALL, translate=[17.3, 13.8, 14.4])
    brick.localize(sharded_domain(grid, mesh_shape=(2, 1, 1), rank=1))

    on_brick = fractions_by_global_link(brick, D3Q27, brick.mask.shape)
    on_whole = fractions_by_global_link(whole, D3Q27, grid)

    shared = on_brick.keys() & on_whole.keys()
    assert brick.lattice_origin == (14, 0, 0)
    assert len(on_brick) > 200
    assert len(shared) > 0.8 * len(on_brick)
    for key in shared:
        assert on_brick[key] == pytest.approx(on_whole[key], abs=1e-12)


def test_an_airfoil_of_unbounded_span_is_cut_as_its_section_is() -> None:
    """A 3-D link has the fraction of its projection on the section, whatever its z
    step."""
    section = airfoil((60, 40), 24, [14.3, 20.1], "2412", angle_of_attack_deg=6.0)
    prism = airfoil((60, 40, 6), 24, [14.3, 20.1, 3.0], "2412", angle_of_attack_deg=6.0)
    links = extract_fluid_solid_links(prism.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, (60, 40, 6))
    in_plane = (step[:, :2] != 0).any(dim=1)

    q = prism.link_fractions(nodes, step)

    expected = section.link_fractions(nodes[:, :2], step[:, :2])
    assert int(in_plane.sum()) > 100
    torch.testing.assert_close(q[in_plane], expected[in_plane])


def test_the_end_caps_of_a_finite_span_cut_the_links_along_the_span() -> None:
    """A span of 4.4 about z = 5 has caps at 2.8 and 7.2, so the links from z = 2 and 8
    give 0.8."""
    grid = (60, 40, 12)
    body = airfoil(grid, 30, [14.0, 20.0, 5.0], span=4.4)
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, grid)

    q = body.link_fractions(nodes, step).numpy()

    n, s = nodes.numpy(), step.numpy()
    pure_z = (s[:, 0] == 0) & (s[:, 1] == 0)
    expected = np.where(s[:, 2] > 0, 2.8 - n[:, 2], n[:, 2] - 7.2)
    assert body.mask.any(dim=(0, 1)).nonzero().flatten().tolist() == [3, 4, 5, 6, 7]
    assert int(pure_z.sum()) > 0
    np.testing.assert_allclose(q[pure_z], expected[pure_z], atol=1e-12)
    np.testing.assert_allclose(q[pure_z], 0.8, atol=1e-12)


def test_the_fractions_of_a_finite_span_are_the_first_crossing_of_the_prism() -> None:
    grid = (50, 36, 10)
    body = airfoil(
        grid, 24, [12.0, 18.0, 4.5], "2412", span=5.4, angle_of_attack_deg=7.0
    )
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, grid)
    polygon = PolygonPath(body.outline())

    def in_prism(points: np.ndarray) -> np.ndarray:
        return polygon.contains_points(points[:, :2]) & (
            np.abs(points[:, 2] - 4.5) <= 5.4 / 2
        )

    q = body.link_fractions(nodes, step).numpy()

    every = slice(None, None, 3)
    cut = ~in_prism(nodes.numpy())[every]
    oracle = oracle_fractions(in_prism, nodes[every], step[every], 2001)
    np.testing.assert_allclose(q[every][cut], oracle[cut], atol=1e-3)


# ---------------------------------------------------------------- the other shapes


def test_the_axis_links_of_a_disk_are_cut_at_the_circle() -> None:
    """A link along x from (x, y) meets the circle where ``(x + t - cx)**2 = r**2 - (y - cy)**2``."""
    grid, centre, radius = (40, 40), (19.3, 20.6), 9.4
    disk = Cylinder(centre, radius, grid, CPU64, WALL)
    links = extract_fluid_solid_links(disk.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, grid)

    q = disk.link_fractions(nodes, step).numpy()

    n, s = nodes.numpy(), step.numpy()
    along_x = (s[:, 0] != 0) & (s[:, 1] == 0)
    chord = np.sqrt(radius**2 - (n[:, 1] - centre[1]) ** 2)
    expected = np.where(
        s[:, 0] > 0, centre[0] - chord - n[:, 0], n[:, 0] - (centre[0] + chord)
    )
    assert int(along_x.sum()) > 20
    np.testing.assert_allclose(q[along_x], expected[along_x], atol=1e-12)


def test_the_fractions_of_a_finite_cylinder_are_the_first_crossing_of_the_solid() -> (
    None
):
    """
    A link that enters through an end cap is cut at the cap, not at the lateral wall.

    A link with a z component and an xy component that starts above the cap and lands
    inside the disk crosses the cap plane before any lateral surface.
    """
    grid, centre, radius, length = (30, 28, 12), (14.3, 13.7, 6.0), 7.2, 6.3
    body = Cylinder(centre, radius, grid, CPU64, WALL, length=length)
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, grid)

    def in_cylinder(points: np.ndarray) -> np.ndarray:
        return (
            np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1]) <= radius
        ) & (np.abs(points[:, 2] - centre[2]) <= length / 2)

    q = body.link_fractions(nodes, step).numpy()

    oracle = oracle_fractions(in_cylinder, nodes, step, 8001)
    n, s = nodes.numpy(), step.numpy()
    landing = n + oracle[:, None] * s
    on_cap = np.isclose(np.abs(landing[:, 2] - centre[2]), length / 2, atol=1e-9)
    oblique = (s[:, :2] != 0).any(axis=1) & (s[:, 2] != 0)
    assert int((on_cap & oblique).sum()) > 50
    np.testing.assert_allclose(q, oracle, atol=1e-9)


def test_the_fractions_of_a_sphere_are_the_first_crossing_of_the_ball() -> None:
    grid, centre, radius = (26, 24, 22), (12.4, 11.9, 10.7), 6.3
    body = Sphere(centre, radius, grid, CPU64, WALL)
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, grid)

    def in_ball(points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(points - np.array(centre), axis=-1) <= radius

    q = body.link_fractions(nodes, step).numpy()

    np.testing.assert_allclose(
        q, oracle_fractions(in_ball, nodes, step, 8001), atol=1e-9
    )
    assert bool((q < 0.5).any() and (q > 0.5).any())


def test_the_fractions_of_a_mesh_are_the_first_crossing_of_its_surface(
    tmp_path: Path,
) -> None:
    stl = tmp_path / "ball.stl"
    trimesh.creation.icosphere(subdivisions=2, radius=5.0).export(stl)
    body = Mesh(str(stl), (28, 28, 28), CPU64, WALL, translate=[14.3, 13.8, 14.4])
    links = extract_fluid_solid_links(body.mask, D3Q27, periodic=False)
    nodes, step = link_vectors(links, D3Q27, (28, 28, 28))
    surface = body.surface_mesh
    assert surface is not None

    q = body.link_fractions(nodes, step).numpy()

    every = slice(None, None, 20)
    oracle = oracle_fractions(surface.contains, nodes[every], step[every], 401)
    assert int((oracle != 0.5).sum()) > 0.5 * len(oracle)
    np.testing.assert_allclose(q[every], oracle, atol=MESH_CONTAINS_TOLERANCE)


def test_the_fractions_of_a_2d_mesh_are_cut_in_its_mid_plane() -> None:
    """The disk of the asset is off the cell centres, so that no link ends on its
    surface."""
    body = Mesh(str(ASSET), (80, 80), CPU64, WALL, translate=[40.3, 39.7, 0.0])
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, (80, 80))
    surface = body.surface_mesh
    assert surface is not None
    mid = surface.bounds[:, 2].mean()

    def inside(points: np.ndarray) -> np.ndarray:
        return surface.contains(np.column_stack([points, np.full(len(points), mid)]))

    q = body.link_fractions(nodes, step).numpy()

    every = slice(None, None, 4)
    oracle = oracle_fractions(inside, nodes[every], step[every], 401)
    np.testing.assert_allclose(q[every], oracle, atol=MESH_CONTAINS_TOLERANCE)


def test_a_link_that_stops_short_of_a_mesh_meets_nothing(tmp_path: Path) -> None:
    """
    The box of 4 cells about x = 10 has its face at x = 8.

    From x = 6.5 the link ends at 7.5, from 7.2 it reaches the face at 0.8.
    """
    stl = write_box_stl(tmp_path / "box.stl")
    body = Mesh(str(stl), (20, 20, 20), CPU64, WALL, translate=[10.0, 10.0, 10.0])

    q = body.link_fractions(vectors([6.5, 10.0, 10.0]), vectors([1.0, 0.0, 0.0]))
    reaching = body.link_fractions(vectors([7.2, 10.0, 10.0]), vectors([1.0, 0.0, 0.0]))

    assert float(q) == 0.5
    assert float(reaching) == pytest.approx(0.8, abs=1e-12)


def test_the_links_of_a_2d_mesh_are_cut_in_the_mid_plane_of_the_mesh(
    tmp_path: Path,
) -> None:
    """
    A cone of radius 10 at its base has radius 5 at mid height.

    The voxel mask of a 2-D grid is the union of the slices, a disk of radius 10. The
    rays run in the mid plane, so a link from the edge of that disk does not reach the
    surface at mid height.
    """
    stl = tmp_path / "cone.stl"
    cone = trimesh.creation.cone(radius=10.0, height=20.0)
    cone.apply_translation([0.0, 0.0, -10.0])
    cone.export(stl)
    body = Mesh(str(stl), (60, 60), CPU64, WALL, translate=[30.3, 29.6, 0.0])
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, (60, 60))

    q = body.link_fractions(nodes, step)

    assert links.n_links > 40
    assert bool((q == 0.5).all())


def test_a_box_has_its_wall_halfway_along_every_link() -> None:
    body = Box([10, 12], [30, 25], (48, 40), CPU64, WALL)
    links = extract_fluid_solid_links(body.mask, D2Q9, periodic=False)
    nodes, step = link_vectors(links, D2Q9, (48, 40))

    q = body.link_fractions(nodes, step)

    assert links.n_links > 0
    assert bool((q == 0.5).all())


def test_a_thin_wall_does_not_cut_links() -> None:
    wall = RigidWall(
        axis=0,
        position=5,
        start=0,
        end=8,
        spatial_grid=(16, 16),
        numeric=CPU64,
        boundary_spec=WALL,
    )

    with pytest.raises(TypeError, match="RigidWall"):
        wall.link_fractions(
            torch.zeros((1, 2), dtype=torch.float64),
            torch.ones((1, 2), dtype=torch.float64),
        )
