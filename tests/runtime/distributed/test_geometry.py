# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The run's spatial geometry, read off its grid and layout
(`neurde/runtime/distributed/geometry.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.runtime.distributed.geometry import SpatialGeometry, geometry_for_local_grid
from tests.support.contexts import grid_context, sharded_domain


def test_undecomposed_geometry_is_the_whole_grid() -> None:
    shape = (8, 16)

    geometry = grid_context(shape, dx=0.25).geometry

    assert geometry == SpatialGeometry(
        global_shape=shape,
        local_shape=shape,
        local_start=(0, 0),
        domain_lengths=(2.0, 4.0),
    )
    assert geometry.ndim == 2


def test_decomposed_geometry_is_this_rank_s_brick_of_the_whole_domain() -> None:
    """The lengths describe the whole domain; only the shape and start are local."""
    domain = sharded_domain((16, 16), mesh_shape=(1, 2), rank=1, periodic=False)

    geometry = grid_context((16, 16), dx=0.125, domain=domain).geometry

    assert geometry.global_shape == (16, 16)
    assert geometry.local_shape == (16, 8)
    assert geometry.local_start == (0, 8)
    assert geometry.domain_lengths == (2.0, 2.0)


def test_a_layout_of_another_grid_is_refused() -> None:
    """The model grid is the global one; a rank's brick in its place is refused."""
    domain = sharded_domain((16, 16), mesh_shape=(1, 2), rank=1, periodic=False)

    with pytest.raises(NotImplementedError, match="partitioned for the grid"):
        grid_context((16, 8), dx=0.125, domain=domain)


def test_spatial_geometry_axis_global_coordinates_undecomposed() -> None:
    geometry = SpatialGeometry(
        global_shape=(8, 4),
        local_shape=(8, 4),
        local_start=(0, 0),
        domain_lengths=(1.0, 1.0),
    )

    coord, n_global = geometry.axis_global_coordinates(
        0, 8, device=torch.device("cpu"), dtype=torch.float64
    )

    assert n_global == 8
    assert torch.equal(coord, torch.arange(8, dtype=torch.float64))


def test_geometry_for_local_grid_decomposed() -> None:
    domain = sharded_domain((16, 4), mesh_shape=(2, 1), rank=1, periodic=False)

    geometry = geometry_for_local_grid((8, 4), domain)
    coord, n_global = geometry.axis_global_coordinates(
        0, 8, device=torch.device("cpu"), dtype=torch.float64
    )

    assert n_global == 16
    assert torch.equal(coord, torch.arange(8, 16, dtype=torch.float64))
