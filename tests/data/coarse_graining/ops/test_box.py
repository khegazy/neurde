# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The box filter and its time windows: `neurde/data/coarse_graining/ops/box.py`.

What the box filter must preserve on a periodic field, and how the time axis is cut into
coarse frames.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from neurde.data.coarse_graining.ops.box import (
    box_coarsen,
    coarse_time_windows,
    spatial_block_factors,
)
from neurde.fields import RolloutAxes
from tests.support import strategies as st_k


def _coarsen(field: st_k.PeriodicField, values: np.ndarray) -> np.ndarray:
    """The box filter of *values* with the factors of *field*, as numpy."""
    axes = RolloutAxes(len(field.spatial_factors))
    return box_coarsen(
        values,
        axes,
        field.spatial_factors,
        field.temporal_factor,
    ).compute()


@pytest.mark.property
@given(field=st_k.periodic_fields())
def test_the_box_filter_conserves_the_mean(field: st_k.PeriodicField) -> None:
    """Every fine cell lands in exactly one equal-sized block, so no mass is created."""
    coarse = _coarsen(field, field.values)

    np.testing.assert_allclose(coarse.mean(), field.values.mean(), rtol=1e-9, atol=1e-9)


@pytest.mark.property
@given(field=st_k.periodic_fields())
def test_the_box_filter_commutes_with_whole_cell_translation(
    field: st_k.PeriodicField,
) -> None:
    """Shifting a periodic field by *k* coarse cells before or after filtering
    agrees."""
    rank = len(field.spatial_factors)
    space = tuple(range(3, 3 + rank))
    fine_shift = [k * f for k, f in zip(field.coarse_shifts, field.spatial_factors)]

    shifted_first = _coarsen(field, np.roll(field.values, fine_shift, axis=space))
    filtered_first = np.roll(
        _coarsen(field, field.values), field.coarse_shifts, axis=space
    )

    np.testing.assert_allclose(shifted_first, filtered_first, rtol=1e-9, atol=1e-9)


def test_a_target_that_does_not_divide_the_grid_is_refused() -> None:
    """A 32-cell axis cannot be cut into 10 equal blocks: refuse, do not truncate."""
    with pytest.raises(ValueError, match="not divisible"):
        spatial_block_factors([32, 32], [10, 10])


def test_a_target_of_another_rank_is_refused() -> None:
    with pytest.raises(ValueError, match="same length"):
        spatial_block_factors([32, 32], [16])


def test_the_windows_start_at_the_first_step_and_a_partial_one_is_dropped() -> None:
    """The initial condition is not a slot of the time axis, so the windows start at the
    first step; a trailing partial window makes no coarse frame."""
    windows = coarse_time_windows(9, 2)

    assert windows == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]


@pytest.mark.property
@given(spec=st_k.window_specs())
def test_coarse_time_windows_tile_the_time_axis(spec: st_k.WindowSpec) -> None:
    """Windows are disjoint and contiguous from frame 0, each is a whole factor, and
    fewer than one factor of frames is left over."""
    windows = coarse_time_windows(spec.n_time, spec.temporal_factor)

    starts = [w.start for w in windows]
    stops = [w.stop for w in windows]
    assert starts[1:] == stops[:-1]
    if windows:
        assert starts[0] == 0
    lengths = [w.stop - w.start for w in windows]
    assert set(lengths) <= {spec.temporal_factor}
    covered = stops[-1] if windows else 0
    assert 0 <= spec.n_time - covered < spec.temporal_factor
