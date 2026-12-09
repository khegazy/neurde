# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Ghost-node Neumann and Dirichlet reconstruction for continuum IBM
(neurde/ibm/ghost_neumann.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import trimesh
from neurde.config.common.walls import WallConditionConfig
from neurde.ibm.ghost_neumann import (
    apply_adiabatic_ghost_temperature,
    apply_dirichlet_fluid_temperature,
    apply_dirichlet_ghost_temperature,
    build_box_ghost_stencil,
    build_cylinder_ghost_stencil,
    build_ghost_stencil,
    build_mesh_ghost_stencil,
    build_sphere_ghost_stencil,
    fluid_rim_mask_from_solid,
    ghost_mask_from_solid,
    interpolate_temperature_at_points,
)
from neurde.obstacles.geometry import Airfoil, BaseObstacle, Mesh, Sphere
from tests.support import obstacles
from tests.support.contexts import CPU64

_DEFAULT_WALL = WallConditionConfig()
GRID = (16, 16)


def test_ghost_mask_solid_with_fluid_neighbour() -> None:
    solid = torch.zeros(8, 8, dtype=torch.bool)
    solid[2:5, 2:5] = True
    ghost = ghost_mask_from_solid(solid)
    # Interior solid cell (3,3) has only solid neighbours → not ghost.
    assert not bool(ghost[3, 3])
    # Edge of the block touches fluid.
    assert bool(ghost[2, 3])
    assert bool(ghost[4, 3])
    assert not bool(ghost[0, 0])
    rim = fluid_rim_mask_from_solid(solid)
    assert bool(rim[1, 3])  # fluid neighbour of solid edge
    assert not bool(rim[2, 3])  # solid edge is not fluid
    assert not bool(rim[3, 3])


def test_ghost_mask_3d_six_neighbour() -> None:
    solid = torch.zeros(6, 6, 6, dtype=torch.bool)
    solid[2:5, 2:5, 2:5] = True
    ghost = ghost_mask_from_solid(solid)
    assert not bool(ghost[3, 3, 3])
    assert bool(ghost[2, 3, 3])
    assert bool(ghost[3, 2, 3])
    assert bool(ghost[3, 3, 4])


def test_box_adiabatic_copies_image_temperature() -> None:
    """Uniform fluid T → ghost cells match (adiabatic Q_B=0)."""
    dtype = torch.float64
    geom = obstacles.box([4, 4], [11, 7], grid=GRID)
    stencil = build_box_ghost_stencil(geom, dtype=dtype)
    assert stencil.n_ghost > 0
    T0 = 0.25
    temp = torch.full((1, 1, 16, 16), T0, dtype=dtype)
    # Mild gradient outside solid so IP sampling is nontrivial if broken.
    y = torch.arange(16, dtype=dtype).view(1, 1, 1, 16)
    temp = temp + 0.01 * y
    out = apply_adiabatic_ghost_temperature(
        temp, stencil, wall_temperature_gradient=0.0
    )
    gi = stencil.ghost_coords[:, 0]
    gj = stencil.ghost_coords[:, 1]
    t_gn = out[0, 0, gi, gj]
    t_ip = interpolate_temperature_at_points(
        temp, stencil.image_points, fluid_mask=~stencil.solid
    )[0, 0]
    assert torch.allclose(t_gn, t_ip, rtol=0, atol=1e-12)


def test_box_dirichlet_reflection() -> None:
    """``T_GN = 2 T_B − T_IP`` places wall-face Dirichlet at midpoint."""
    dtype = torch.float64
    geom = obstacles.box([4, 4], [11, 7], grid=GRID)
    stencil = build_box_ghost_stencil(geom, dtype=dtype)
    assert stencil.n_ghost > 0
    T_B = 0.2
    temp = torch.full((1, 1, 16, 16), 0.25, dtype=dtype)
    y = torch.arange(16, dtype=dtype).view(1, 1, 1, 16)
    temp = temp + 0.01 * y
    out = apply_dirichlet_ghost_temperature(temp, stencil, wall_temperature=T_B)
    gi = stencil.ghost_coords[:, 0]
    gj = stencil.ghost_coords[:, 1]
    t_gn = out[0, 0, gi, gj]
    t_ip = interpolate_temperature_at_points(
        temp, stencil.image_points, fluid_mask=~stencil.solid
    )[0, 0]
    assert torch.allclose(t_gn, 2.0 * T_B - t_ip, rtol=0, atol=1e-12)
    # Midpoint between GN and IP recovers T_B.
    assert torch.allclose(0.5 * (t_gn + t_ip), torch.full_like(t_gn, T_B), atol=1e-12)


def test_box_dirichlet_clamp() -> None:
    geom = obstacles.box([4, 4], [11, 7], grid=GRID)
    stencil = build_box_ghost_stencil(geom, dtype=torch.float64)
    out = apply_dirichlet_ghost_temperature(
        torch.ones(1, 1, 16, 16, dtype=torch.float64),
        stencil,
        wall_temperature=0.2,
        reconstruction="clamp",
    )
    gi = stencil.ghost_coords[:, 0]
    gj = stencil.ghost_coords[:, 1]
    assert torch.allclose(
        out[0, 0, gi, gj],
        torch.full((stencil.n_ghost,), 0.2, dtype=torch.float64),
    )


def test_box_dirichlet_fluid_rim_clamp() -> None:
    geom = obstacles.box([4, 4], [11, 7], grid=GRID)
    stencil = build_box_ghost_stencil(geom, dtype=torch.float64)
    temp = torch.ones(1, 1, 16, 16, dtype=torch.float64)
    out, coords = apply_dirichlet_fluid_temperature(
        temp, stencil.solid, wall_temperature=0.2
    )
    assert coords.numel() > 0
    assert torch.allclose(
        out[0, 0, coords[:, 0], coords[:, 1]],
        torch.full((coords.shape[0],), 0.2, dtype=torch.float64),
    )
    # Solid cells untouched.
    assert torch.allclose(out[0, 0][stencil.solid], temp[0, 0][stencil.solid])


def test_cylinder_ghost_stencil_nonempty() -> None:
    dtype = torch.float64
    geom = obstacles.cylinder([16, 16], 6.0, grid=(32, 32))
    stencil = build_cylinder_ghost_stencil(geom, dtype=dtype)
    assert stencil.n_ghost > 0
    assert bool(stencil.solid[16, 16])
    assert not bool(stencil.ghost[16, 16])  # deep interior


def test_sphere_adiabatic_copies_image_temperature() -> None:
    dtype = torch.float64
    sph = Sphere(
        center=[12.0, 12.0, 12.0],
        radius=5.0,
        spatial_grid=(24, 24, 24),
        numeric=CPU64,
        boundary_spec=_DEFAULT_WALL,
    )
    stencil = build_sphere_ghost_stencil(sph, dtype=dtype)
    assert stencil.n_ghost > 0
    assert not bool(stencil.ghost[12, 12, 12])
    temp = torch.full((1, 1, 24, 24, 24), 0.3, dtype=dtype)
    z = torch.arange(24, dtype=dtype).view(1, 1, 1, 1, 24)
    temp = temp + 0.002 * z
    out = apply_adiabatic_ghost_temperature(
        temp, stencil, wall_temperature_gradient=0.0
    )
    coords = tuple(stencil.ghost_coords[:, d] for d in range(3))
    t_gn = out[(0, 0, *coords)]
    t_ip = interpolate_temperature_at_points(
        temp, stencil.image_points, fluid_mask=~stencil.solid
    )[0, 0]
    assert torch.allclose(t_gn, t_ip, rtol=0, atol=1e-12)


def test_mesh_ghost_stencil_2d_extruded_disk(tmp_path: Path) -> None:
    mesh = trimesh.creation.cylinder(radius=5.0, height=4.0, sections=48)
    assert mesh.is_watertight
    path = tmp_path / "disk.glb"
    mesh.export(path)
    geom = Mesh(
        path=str(path),
        spatial_grid=(32, 32),
        numeric=CPU64,
        boundary_spec=_DEFAULT_WALL,
        translate=[16.0, 16.0, 0.0],
        scale=1.0,
    )
    stencil = build_mesh_ghost_stencil(geom, dtype=torch.float64)
    assert stencil.n_ghost > 0
    assert stencil.image_points.shape[-1] == 2
    assert stencil.ghost_coords.shape[-1] == 2


class Pillar(BaseObstacle):
    """An obstacle that this test file defines and gives a stencil builder."""

    def create_mask(self) -> None:
        self.mask = torch.zeros(self.spatial_grid, dtype=torch.bool)


SENTINEL = build_box_ghost_stencil(
    obstacles.box([2, 2], [4, 4], grid=GRID), dtype=torch.float64
)


@build_ghost_stencil.register(Pillar)
def build_pillar_ghost_stencil(geometry, *, dtype):
    return SENTINEL


def test_a_stencil_builder_registered_for_a_new_obstacle_builds_its_stencil() -> None:
    body = Pillar(spatial_grid=GRID, numeric=CPU64, boundary_spec=_DEFAULT_WALL)

    assert build_ghost_stencil(body, dtype=torch.float64) is SENTINEL


def test_the_dispatcher_calls_the_builder_of_the_geometry() -> None:
    box = obstacles.box([2, 2], [6, 5], grid=GRID)

    stencil = build_ghost_stencil(box, dtype=torch.float64)

    assert torch.equal(
        stencil.ghost_coords,
        build_box_ghost_stencil(box, dtype=torch.float64).ghost_coords,
    )
    assert stencil.ghost_coords.shape[0] > 0


def test_an_obstacle_without_a_stencil_builder_is_refused() -> None:
    section = Airfoil("0030", 12.0, [2.0, 8.0], GRID, CPU64, _DEFAULT_WALL)

    with pytest.raises(TypeError, match=r"no stencil builder for Airfoil.*register"):
        build_ghost_stencil(section, dtype=torch.float64)
