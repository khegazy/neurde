# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The continuum-IBM manager (neurde/ibm/manager.py,
neurde/solver/lbm/continuum_ibm_manager.py): what a real solver's setup builds and what
the manager writes for a given flow."""

from __future__ import annotations

import pytest
import torch
from neurde.ibm.delta import get_delta_kernel
from neurde.ibm.weights import sprint_error
from neurde.obstacles.geometry import Cylinder
from tests.support.assertions import narrow
from tests.support.ibm import (
    cylinder_ibm_solver,
    ibm_manager,
    lattice_fields,
    lbm_ibm_manager,
)


def _freestream_force(
    interior: str, grid: tuple[int, int] = (48, 48), radius: float = 8.0
) -> torch.Tensor:
    solver = cylinder_ibm_solver(grid=grid, radius=radius, ibm=[f"interior={interior}"])
    force, _ = ibm_manager(solver).assemble_sources(
        lattice_fields(grid, velocity=[0.05, 0.0]), include_energy=False
    )
    assert force is not None
    return force


def _at_rest_force(radius_dot: float) -> torch.Tensor:
    """The force on an obstacle whose radius grows at *radius_dot*, in a fluid at
    rest."""
    grid = (32, 32)
    solver = cylinder_ibm_solver(grid=grid, ibm=["interior=fluid", "thermal=none"])
    manager = ibm_manager(solver)
    manager.apply_control_geometry_params(
        updates={"body": {"radius": 6.0}}, radius_dots={"body": radius_dot}
    )
    force, _ = manager.assemble_sources(
        lattice_fields(grid, velocity=[0.0, 0.0]), include_energy=False
    )
    assert force is not None
    return force


@pytest.mark.parametrize("delta", ["peskin_4", "cosine_1_5"])
def test_manager_applies_weight_calibration_on_setup(delta: str) -> None:
    """Setup calibrates the marker weights for the obstacle's own kernel (and only that
    one)."""
    solver = cylinder_ibm_solver(
        radius=5.0,
        ibm=[f"delta={delta}", "weight_calibration=reciprocal", "thermal=none"],
    )
    obstacle = ibm_manager(solver).obstacles[0]
    assert obstacle.delta_s is not None and obstacle.positions is not None

    own_kernel = sprint_error(
        obstacle.positions,
        obstacle.delta_s,
        spatial_grid=(32, 32),
        kernel=get_delta_kernel(obstacle.ibm.delta),
    )

    assert float(own_kernel.max()) < 1e-4
    if delta != "peskin_4":
        other = sprint_error(
            obstacle.positions, obstacle.delta_s, spatial_grid=(32, 32)
        )
        assert float(other.max()) > 1e-3


def test_manager_stationary_opposes_slip() -> None:
    """A freestream past a stationary obstacle is decelerated at the markers."""
    force = _freestream_force("fluid")

    assert float(force[:, 0].sum()) < 0.0


def test_volume_forced_opposes_interior_slip() -> None:
    """The deep-interior Eulerian force engages when ``interior: volume_forced``."""
    grid, radius = (48, 48), 8.0
    surface = _freestream_force("fluid", grid, radius)
    volume = _freestream_force("volume_forced", grid, radius)
    xs, ys = torch.meshgrid(
        torch.arange(grid[0], dtype=torch.float64),
        torch.arange(grid[1], dtype=torch.float64),
        indexing="ij",
    )
    deep = (xs - 24.0) ** 2 + (ys - 24.0) ** 2 <= (radius - 1.5) ** 2

    # Surface-only force is concentrated at the ring; volume forcing opposes deep inside.
    assert float(volume[0, 0][deep].mean()) < float(surface[0, 0][deep].mean())
    assert float(volume[0, 0][deep].mean()) < 0.0


def test_the_volume_force_acts_on_the_cells_one_cell_inside_the_surface() -> None:
    """
    What volume forcing adds to the surface force is held to the interior, less a one-
    cell shell.

    The shell is the cells under the surface markers, so that the two forces do not
    count the interface ring twice.
    """
    grid, radius = (48, 48), 8.0
    surface = _freestream_force("fluid", grid, radius)
    volume = _freestream_force("volume_forced", grid, radius)
    xs, ys = torch.meshgrid(
        torch.arange(grid[0], dtype=torch.float64),
        torch.arange(grid[1], dtype=torch.float64),
        indexing="ij",
    )
    interior = (xs - 24.0) ** 2 + (ys - 24.0) ** 2 <= (radius - 1.0) ** 2

    added = (volume - surface)[0, 0].abs() > 0.0

    assert int(interior.sum()) > 100
    assert torch.equal(added, interior)


def test_the_solid_of_a_manager_is_the_whole_mask_of_its_obstacle() -> None:
    manager = ibm_manager(cylinder_ibm_solver(grid=(32, 32), radius=6.0))
    obstacle = manager.obstacles[0]

    solid = manager.solid_mask()

    assert solid is not None
    assert torch.equal(solid, obstacle.geometry.mask)
    assert int(solid.sum()) > int(obstacle.geometry.interior_mask(1.0).sum())


def test_isothermal_obstacle_writes_a_cooling_energy_source() -> None:
    """A warm fluid next to an isothermal wall loses energy: the combined source is negative."""
    grid = (40, 40)
    solver = cylinder_ibm_solver(
        grid=grid,
        ibm=["thermal=isothermal", "wall_temperature=1.0", "marker_spacing=1.0"],
    )
    fields = lattice_fields(grid, velocity=[0.02, 0.0], temperature=1.1)

    lbm_ibm_manager(solver).apply_assembled_sources(fields, Cv=2.5)

    assert "energy_source" in fields.forcing
    assert float(fields.forcing["energy_source"].sum()) < 0.0


def test_control_geometry_params_move_the_radius_and_its_rate() -> None:
    solver = cylinder_ibm_solver(radius=5.0, ibm=["thermal=none"])
    manager = ibm_manager(solver)

    manager.apply_control_geometry_params(
        updates={"body": {"radius": 8.0}}, radius_dots={"body": 0.25}
    )

    obstacle = manager.obstacles[0]
    assert float(narrow(obstacle.geometry, Cylinder).radius) == 8.0
    assert obstacle.radius_dot == pytest.approx(0.25, abs=1e-15)
    assert obstacle.positions is not None
    centre = torch.tensor([16.0, 16.0], dtype=torch.float64)
    radii = torch.linalg.norm(obstacle.positions - centre, dim=-1)
    assert float(radii.mean()) == pytest.approx(8.0, abs=0.5)


def test_radius_rate_drives_the_markers_outward_in_proportion() -> None:
    """
    At rest, an obstacle whose radius grows at ``R_dot`` asks for ``u_d = R_dot n``:

    the force is radially outward, nets to nothing, and doubles with the rate.
    """
    slow = _at_rest_force(0.25)
    fast = _at_rest_force(0.5)
    xs, ys = torch.meshgrid(
        torch.arange(32, dtype=torch.float64),
        torch.arange(32, dtype=torch.float64),
        indexing="ij",
    )
    radial = torch.stack([xs - 16.0, ys - 16.0])

    work = float((radial * fast[0]).sum())

    assert work > 0.0
    torch.testing.assert_close(
        fast.sum(dim=(0, 2, 3)),
        torch.zeros(2, dtype=torch.float64),
        atol=1e-9,
        rtol=0.0,
    )
    torch.testing.assert_close(fast, 2.0 * slow, rtol=1e-6, atol=1e-12)
