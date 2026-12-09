# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Marker placement and marker-borne velocities for continuum IBM
(neurde/ibm/markers.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import trimesh
from neurde.config.common.walls import WallConditionConfig
from neurde.ibm.markers import (
    box_surface_markers,
    cylinder_surface_markers,
    markers_for_geometry,
    mesh_surface_markers,
    radial_normal_velocity,
    rigid_rotation_velocity,
)
from neurde.obstacles.geometry import (
    Airfoil,
    BaseObstacle,
    Box,
    Cylinder,
    Mask,
    Mesh,
    RigidWall,
    Sphere,
)
from tests.support.assertions import present
from tests.support.contexts import CPU64

_DEFAULT_WALL = WallConditionConfig()


def test_box_markers_omit_endcaps_when_spanning_periodic_width() -> None:
    """Full-width Couette plate: only top/bottom faces (no left/right seam)."""
    pos, ds, _nrm = box_surface_markers(
        low=[0, 8],
        high=[47, 10],
        spatial_grid=(48, 120),
        device=torch.device("cpu"),
        spacing=1.0,
    )
    assert pos.numel() > 0
    assert ds.numel() == pos.shape[0]
    assert float(ds.min()) > 0.0
    # Both horizontal faces get a full row of markers (not one reversed stub).
    ys = pos[:, 1]
    assert torch.all(((ys - 7.5).abs() < 1e-9) | ((ys - 10.5).abs() < 1e-9))
    n_lo = int(((ys - 7.5).abs() < 1e-9).sum())
    n_hi = int(((ys - 10.5).abs() < 1e-9).sum())
    assert n_lo >= 40 and n_hi >= 40
    # Channel-only: bottom plate keeps high-y (gap) face.
    pos_ch, ds_ch, _nrm = box_surface_markers(
        low=[0, 8],
        high=[47, 10],
        spatial_grid=(48, 120),
        device=torch.device("cpu"),
        spacing=1.0,
        faces="channel",
    )
    assert torch.all((pos_ch[:, 1] - 10.5).abs() < 1e-9)
    assert int(pos_ch.shape[0]) == n_hi
    assert float(ds_ch.min()) > 0.0
    # Top plate channel face is low-y.
    pos_top, _, _nrm = box_surface_markers(
        low=[0, 108],
        high=[47, 110],
        spatial_grid=(48, 120),
        device=torch.device("cpu"),
        spacing=1.0,
        faces="channel",
    )
    assert torch.all((pos_top[:, 1] - 107.5).abs() < 1e-9)
    # Partial-width box still gets four faces with positive Δs.
    pos4, ds4, nrm4 = box_surface_markers(
        low=[10, 8],
        high=[30, 10],
        spatial_grid=(48, 120),
        device=torch.device("cpu"),
        spacing=1.0,
    )
    assert float(ds4.min()) > 0.0
    xs, ys = pos4[:, 0], pos4[:, 1]
    assert torch.any((xs - (10 - 0.5)).abs() < 1e-9)
    assert torch.any((xs - (30 + 0.5)).abs() < 1e-9)
    assert torch.any((ys - (8 - 0.5)).abs() < 1e-9)
    assert torch.any((ys - (10 + 0.5)).abs() < 1e-9)
    assert nrm4.shape == pos4.shape


def test_mesh_surface_markers_match_cylinder_radius() -> None:
    """Mid-plane section of extruded-disk GLB ≈ analytic circumference."""
    asset = (
        Path(__file__).resolve().parents[2]
        / "simulations"
        / "flow_around_objects"
        / "assets"
        / "cylinder_prism.glb"
    )
    assert asset.is_file(), f"missing mesh asset {asset}"
    geom = Mesh(
        path=str(asset),
        spatial_grid=(80, 80),
        numeric=CPU64,
        boundary_spec=_DEFAULT_WALL,
        translate=[40.0, 40.0, 0.0],
        scale=1.0,
    )
    pos, ds, _nrm = mesh_surface_markers(geom, spacing=1.0)
    assert pos.shape[0] >= 8
    assert ds.shape == (pos.shape[0],)
    assert float(ds.min()) > 0.0
    c = torch.tensor([40.0, 40.0], dtype=torch.float64)
    radii = torch.linalg.norm(pos - c, dim=-1)
    assert abs(float(radii.mean()) - 20.0) < 0.5
    # Perimeter ≈ 2πR
    assert (
        abs(float(ds.sum()) - 2.0 * 3.141592653589793 * 20.0) / (2 * 3.1416 * 20) < 0.05
    )


def test_mesh_surface_markers_3d_sphere(tmp_path: Path) -> None:
    stl = tmp_path / "sphere.stl"
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    mesh.export(stl)
    geom = Mesh(
        path=str(stl),
        spatial_grid=(32, 32, 32),
        numeric=CPU64,
        boundary_spec=_DEFAULT_WALL,
        translate=[16.0, 16.0, 16.0],
        scale=1.0,
    )
    pos, ds, _nrm = mesh_surface_markers(geom, spacing=2.0)
    assert pos.shape[-1] == 3
    assert pos.shape[0] >= 32
    assert ds.shape == (pos.shape[0],)
    assert abs(float(ds.sum()) - float(present(geom.surface_mesh).area)) < 1e-6
    c = torch.tensor([16.0, 16.0, 16.0], dtype=torch.float64)
    radii = torch.linalg.norm(pos - c, dim=-1)
    assert abs(float(radii.mean()) - 5.0) < 0.4


def test_radial_normal_velocity_unit_circle() -> None:
    pos, _, _nrm = cylinder_surface_markers(
        center=[0.0, 0.0],
        radius=5.0,
        spatial_grid=(32, 32),
        device=torch.device("cpu"),
        spacing=1.0,
    )
    u = radial_normal_velocity(pos, [0.0, 0.0], radius_dot=2.0)
    # |u| = |R_dot| and u parallel to position.
    speed = torch.linalg.norm(u, dim=-1)
    assert torch.allclose(speed, torch.full_like(speed, 2.0), atol=1e-12)
    n = pos / torch.linalg.norm(pos, dim=-1, keepdim=True)
    assert torch.allclose(u, 2.0 * n, atol=1e-12)


def test_rigid_rotation_velocity_2d() -> None:
    pos = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    u = rigid_rotation_velocity(pos, [0.0, 0.0], omega=2.0)
    # ωz=2: at (1,0) → (0, 2); at (0,1) → (-2, 0)
    assert torch.allclose(u[0], torch.tensor([0.0, 2.0], dtype=torch.float64))
    assert torch.allclose(u[1], torch.tensor([-2.0, 0.0], dtype=torch.float64))


class Pillar(BaseObstacle):
    """An obstacle that this test file defines and gives a marker rule."""

    def create_mask(self) -> None:
        self.mask = torch.zeros(self.spatial_grid, dtype=torch.bool)


@markers_for_geometry.register(Pillar)
def pillar_markers(geometry, *, spacing=1.0, dtype=torch.float64, faces=None):
    """A rule that returns what it was asked, so that a test sees the dispatch."""
    return (
        torch.full((1, 2), spacing, dtype=dtype),
        torch.zeros(1, dtype=dtype),
        torch.zeros(1, 2, dtype=dtype),
    )


def pillar() -> Pillar:
    return Pillar(spatial_grid=(8, 8), numeric=CPU64, boundary_spec=_DEFAULT_WALL)


def test_a_marker_rule_registered_for_a_new_obstacle_places_its_markers() -> None:
    position, _, _ = markers_for_geometry(pillar(), spacing=2.5, dtype=torch.float32)

    assert position.dtype == torch.float32
    assert position.tolist() == [[2.5, 2.5]]


def test_an_obstacle_without_a_marker_rule_is_refused() -> None:
    section = Airfoil("0012", 30.0, [10.0, 20.0], (60, 40), CPU64, _DEFAULT_WALL)

    with pytest.raises(TypeError, match=r"no surface markers for Airfoil.*register"):
        markers_for_geometry(section)


def test_an_obstacle_authors_continuum_ibm_exactly_when_it_has_a_marker_rule() -> None:
    kinds = (Cylinder, Sphere, Box, Airfoil, RigidWall, Mesh, Mask)

    flagged = {kind for kind in kinds if kind.continuum_ibm}

    assert flagged == {Cylinder, Sphere, Box, Mesh}
    assert flagged == {kind for kind in kinds if kind in markers_for_geometry.registry}


def test_the_faces_option_restricts_the_markers_of_a_box_only() -> None:
    box = Box([4, 4], [10, 9], (20, 20), CPU64, _DEFAULT_WALL)
    disk = Cylinder([10.0, 10.0], 4.0, (20, 20), CPU64, _DEFAULT_WALL)

    every_face, _, _ = markers_for_geometry(box, faces="all")
    one_face, _, _ = markers_for_geometry(box, faces=["y_low"])

    assert 0 < one_face.shape[0] < every_face.shape[0]
    assert markers_for_geometry(disk, faces="all")[0].shape[0] > 8
    with pytest.raises(ValueError, match="only applies to Box"):
        markers_for_geometry(disk, faces="channel")


def test_the_markers_of_a_sphere_lie_on_its_surface() -> None:
    ball = Sphere([12.0, 11.0, 10.0], 5.5, (24, 22, 20), CPU64, _DEFAULT_WALL)

    position, weight, normal = markers_for_geometry(ball, spacing=1.0)

    radii = torch.linalg.norm(position - ball.center, dim=-1)
    torch.testing.assert_close(radii, torch.full_like(radii, 5.5))
    assert float(weight.sum()) == pytest.approx(4 * torch.pi * 5.5**2, rel=0.05)
    torch.testing.assert_close(
        normal, (position - ball.center) / radii[:, None], atol=1e-12, rtol=0.0
    )
