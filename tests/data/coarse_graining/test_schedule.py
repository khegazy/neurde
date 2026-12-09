# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""How a coarse-graining run is cut up: `neurde/data/coarse_graining/schedule.py`."""

from __future__ import annotations

import itertools
import math

import pytest
from hypothesis import given
from neurde.data.coarse_graining.schedule import (
    batched_input_time_chunks,
    local_spatial_slices,
)
from tests.support import strategies as st_k


@pytest.mark.property
@given(layout=st_k.brick_layouts())
def test_rank_bricks_tile_the_grid_on_coarsen_factor_edges(
    layout: st_k.BrickLayout,
) -> None:
    """Over every rank of the mesh the bricks of each axis meet edge to edge, from 0 to
    the grid size, and every edge sits on a coarse-cell boundary."""
    bricks = [
        local_spatial_slices(
            layout.global_spatial, layout.mesh_shape, rank, layout.factors
        )
        for rank in range(math.prod(layout.mesh_shape))
    ]

    for axis, (size, factor, parts) in enumerate(
        zip(layout.global_spatial, layout.factors, layout.mesh_shape, strict=True)
    ):
        edges = sorted({(b[axis].start, b[axis].stop) for b in bricks})
        assert len(edges) == parts
        assert edges[0][0] == 0
        assert edges[-1][1] == size
        assert all(a[1] == b[0] for a, b in itertools.pairwise(edges))
        assert all(lo % factor == 0 and hi % factor == 0 for lo, hi in edges)


@pytest.mark.property
@given(spec=st_k.window_specs())
def test_input_time_chunks_sum_to_the_axis_and_stay_on_factor_boundaries(
    spec: st_k.WindowSpec,
) -> None:
    """The chunks add up to the time axis, and every chunk but the last is a whole
    number of factors."""
    parts = batched_input_time_chunks(
        spec.n_time,
        spec.temporal_factor,
        max_fine_times=spec.max_fine_times,
    )

    assert sum(parts) == spec.n_time
    assert all(p % spec.temporal_factor == 0 for p in parts[:-1])
