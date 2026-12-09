# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Writing a stationary mesh obstacle's geometry into a rollout file
(neurde/io/rollout/backends/hdf5/geometry.py)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import trimesh
from neurde.config.common.boundary_conditions import FaceSide
from neurde.config.common.walls import WallConditionConfig
from neurde.io.rollout.backends.adios2.recording import mesh_provenance_attributes
from neurde.io.rollout.backends.hdf5.geometry import (
    read_recording_geometry,
    write_geometry_group,
    write_recording_geometry,
)
from neurde.io.rollout.geometry_metadata import (
    compose_surface_style,
    face_strip_mask,
    recording_geometry_from_masks,
)
from neurde.obstacles.geometry import Mesh
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    IsothermalWall,
)
from tests.support.contexts import CPU64


def test_write_geometry_group(tmp_path: Path) -> None:
    stl = tmp_path / "geo.stl"
    trimesh.creation.box(extents=[4.0, 4.0, 4.0]).export(stl)
    obstacle = Mesh(
        path=str(stl),
        spatial_grid=(16, 16, 16),
        numeric=CPU64,
        boundary_spec=WallConditionConfig(),
        translate=[8.0, 8.0, 8.0],
    )
    h5_path = tmp_path / "rollout.h5"
    with h5py.File(h5_path, "w") as handle:
        geometry = recording_geometry_from_masks(
            solid=torch.zeros(16, 16, dtype=torch.bool)
        )
        written = write_geometry_group(handle, [obstacle], recording_geometry=geometry)
        assert written == 1
        assert "geometry/masks/solid" in handle
        assert "geometry/mesh_0/solid_mask" in handle
        mask = handle["geometry/mesh_0/solid_mask"][...]
        assert mask.shape == (16, 16, 16)
        assert mask.dtype == np.uint8
        assert (
            handle["geometry/mesh_0"].attrs["sha256"] == obstacle.provenance["sha256"]
        )

    attrs = mesh_provenance_attributes([obstacle])
    assert attrs["geometry_mesh_count"] == "1"
    assert "geometry_mesh_0" in attrs


def test_recording_geometry_masks_round_trip_through_a_file(tmp_path: Path) -> None:
    solid = torch.zeros(6, 8, dtype=torch.bool)
    solid[2:4, 3:5] = True
    blanked = solid.clone()
    blanked[2, 3] = False
    geometry = recording_geometry_from_masks(solid=solid, blanked=blanked, overlays=())

    with h5py.File(tmp_path / "geo.h5", "w") as handle:
        write_recording_geometry(handle, geometry)
        loaded = read_recording_geometry(handle)

    assert np.array_equal(loaded.solid, geometry.solid)
    assert np.array_equal(loaded.blanked, geometry.blanked)
    assert np.array_equal(loaded.fluid, geometry.fluid)
    assert loaded.overlays == ()


@pytest.mark.parametrize(
    ("axis", "side", "strip"),
    [(0, "low", (0, slice(None))), (1, "high", (slice(None), -1))],
    ids=["low_x", "high_y"],
)
def test_a_face_strip_is_the_one_cell_layer_on_that_side(
    axis: int, side: FaceSide, strip: tuple[int | slice, int | slice]
) -> None:
    mask = face_strip_mask((4, 5), axis=axis, side=side)

    assert mask.shape == (4, 5)
    assert bool(mask[strip].all())
    assert int(mask.sum()) == mask[strip].numel()


def test_a_composed_surface_style_is_momentum_coloured_and_heat_hatched() -> None:
    style = compose_surface_style(StationaryNoSlip.DISPLAY, IsothermalWall.DISPLAY)

    assert style.color == StationaryNoSlip.DISPLAY.color
    assert style.hatch == IsothermalWall.DISPLAY.hatch
    assert style.key == "stationary_noslip+isothermal"
    assert not style.fill_interior
