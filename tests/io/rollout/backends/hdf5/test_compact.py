# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/backends/hdf5/compact.py`: reclaiming space after a trim."""

from __future__ import annotations

from pathlib import Path

import h5py
from neurde.io.rollout.backends.hdf5.compact import compact_hdf5_file
from neurde.io.rollout.backends.hdf5.trim import trim_rollout_time_axis
from tests.support.rollout_files import time_series_datasets, written_rollout


def test_compacting_a_trimmed_rollout_shrinks_the_file_and_keeps_its_shapes(
    tmp_path: Path,
) -> None:
    """Reserve many slots, use few, trim: only the compaction gives the space back."""
    path = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[64]",
        tmp_path=tmp_path,
        steps=4,
        io={"trim_unused_time_slots": False, "compact_after_trim": False},
    )
    with h5py.File(path, "a") as f:
        for dataset in time_series_datasets(f).values():
            axis = 0 if dataset.ndim <= 2 else 2
            if dataset.maxshape[axis] is None:
                new_shape = list(dataset.shape)
                new_shape[axis] = 2000
                dataset.resize(tuple(new_shape))
                dataset[...] = 1.0
        trim_rollout_time_axis(f, 3)
    before = path.stat().st_size

    compact_hdf5_file(path)

    with h5py.File(path, "r") as f:
        assert f["observables/density"].shape[2] == 3
    assert path.stat().st_size < before
