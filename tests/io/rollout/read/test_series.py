# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/read/series.py`: observable time series of a grouped rollout.

The time axis of a field is axis 2 of ``(B, C, T, *spatial)``; reading a slice at a time
index must not mistake a spatial axis for it.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.read.series import (
    load_observable_at_time_index,
    load_observable_series,
    observable_time_axis,
)
from tests.support.rollout_files import written_rollout

STEPS = 7


def test_observable_time_axis_is_index_two_for_spatial_fields() -> None:
    assert observable_time_axis(np.zeros((1, 2, 52, 60, 120))) == 2


def test_a_time_slice_of_a_two_dimensional_rollout_is_a_whole_frame(
    tmp_path: Path,
) -> None:
    """``data[..., t]`` would pick a spatial column; the slice keeps every cell."""
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path,
        steps=3,
    )

    frame = load_observable_at_time_index(path, "velocity", 1)

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(frame, f["observables/velocity"][:, :, 1])
    assert frame.shape == (1, 2, 6, 4)


@pytest.mark.parametrize("use_fill_value", [True, False], ids=["nan_fill", "zero_fill"])
def test_only_the_cadence_frames_of_a_thinned_rollout_are_written(
    tmp_path: Path, use_fill_value: bool
) -> None:
    """With ``io.save_every_n=3`` the first, every third and the last step are recorded
    (indices 0, 2, 5, 6 of 7); the other slots read as NaN or zero by
    ``use_fill_value``."""
    path = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[8]",
        tmp_path=tmp_path,
        steps=STEPS,
        io={"save_every_n": 3, "use_fill_value": use_fill_value},
    )
    recorded, skipped = (0, 2, 5, 6), (1, 3, 4)

    for index in recorded:
        frame = load_observable_at_time_index(path, "density", index)
        assert np.isfinite(frame).all()
        assert (frame != 0.0).all()
    for index in skipped:
        frame = load_observable_at_time_index(path, "density", index)
        if use_fill_value:
            assert np.isnan(frame).all()
        else:
            assert (frame == 0.0).all()


def test_a_series_can_be_truncated_along_its_time_axis(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=5,
    )

    full = load_observable_series(path, "density")
    truncated = load_observable_series(path, "density", max_time_steps=2)

    assert full.shape == (1, 1, 5, 4, 4)
    np.testing.assert_array_equal(truncated, full[:, :, :2])
