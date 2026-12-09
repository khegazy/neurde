# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The chunks of the per-step series of a rollout HDF5 file: blocks of time slots.

A reader scans ``time/time_index`` whole when it opens a rollout. A series with one slot
for each chunk costs one read for each step. These tests pin the block rule, the way the
writer applies it, and the rewrite of a file that has the old layout.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.backends.hdf5.dataset_creation import (
    SERIES_CHUNK_BYTES,
    SERIES_ITEM_BYTES,
    create_chunked_dataset,
    h5_chunks_for_time_slab_writes,
)
from neurde.io.rollout.backends.hdf5.grow import expand_rollout_time_axis
from neurde.io.rollout.backends.hdf5.rechunk import rechunk_time_series
from neurde.io.rollout.backends.hdf5.trim import time_axis_index, trim_rollout_time_axis
from tests.support.rollout_files import time_series_datasets, written_rollout

BLOCK = SERIES_CHUNK_BYTES // SERIES_ITEM_BYTES


def test_a_series_chunk_is_a_block_of_slots_no_longer_than_the_series() -> None:
    assert h5_chunks_for_time_slab_writes((15_000,)) == (15_000,)
    assert h5_chunks_for_time_slab_writes((10 * BLOCK,)) == (BLOCK,)
    assert h5_chunks_for_time_slab_writes((1,)) == (1,)


def test_a_vector_series_chunk_holds_whole_vectors_within_the_block_size() -> None:
    assert h5_chunks_for_time_slab_writes((100, 2)) == (100, 2)
    assert h5_chunks_for_time_slab_writes((10 * BLOCK, 4)) == (BLOCK // 4, 4)


def test_a_field_keeps_one_time_slot_for_each_chunk() -> None:
    assert h5_chunks_for_time_slab_writes((1, 2, 500, 8, 8)) == (1, 2, 1, 8, 8)


def test_a_fixed_series_shorter_than_the_block_is_created(tmp_path: Path) -> None:
    shape = (7,)
    with h5py.File(tmp_path / "f.h5", "w") as f:
        create_chunked_dataset(
            f, "time/time", shape, h5_chunks_for_time_slab_writes(shape)
        )
        assert f["time/time"].chunks == shape


@pytest.mark.parametrize("shape", [(50,), (50, 2)])
def test_an_expandable_series_grows_and_trims_with_its_fields(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    create_shape = (1, *shape[1:])
    with h5py.File(tmp_path / "f.h5", "w") as f:
        create_chunked_dataset(
            f,
            "time/series",
            create_shape,
            h5_chunks_for_time_slab_writes(shape),
            expandable_time_axis=True,
        )
        assert time_axis_index(shape) == 0
        assert expand_rollout_time_axis(f, 80) == 1
        assert f["time/series"].shape == (80, *shape[1:])
        f["time/series"][79] = 3.0
        assert trim_rollout_time_axis(f, 20) == 1
        assert f["time/series"].shape == (20, *shape[1:])
        assert f["time/series"].chunks == (shape[0], *shape[1:])


def test_a_written_rollout_holds_its_time_series_in_a_few_chunks(
    tmp_path: Path,
) -> None:
    steps = 40
    path = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[16]",
        tmp_path=tmp_path,
        steps=steps,
    )
    with h5py.File(path, "r") as f:
        for name, series in time_series_datasets(f).items():
            if name.startswith("time/") and series.ndim == 1:
                assert series.id.get_num_chunks() == 1, name


def _with_unit_chunks(path: Path) -> dict[str, np.ndarray]:
    """Rewrite every series of *path* with one slot for each chunk; return the values."""
    values: dict[str, np.ndarray] = {}
    with h5py.File(path, "r+") as f:
        for name, series in time_series_datasets(f).items():
            if series.ndim in (1, 2):
                data = series[...]
                attrs = dict(series.attrs)
                maxshape = series.maxshape
                del f[name]
                new = f.create_dataset(
                    name,
                    data=data,
                    chunks=(1, *data.shape[1:]),
                    maxshape=maxshape,
                )
                new.attrs.update(attrs)
                values[name] = data
    return values


def test_rechunking_blocks_the_series_and_keeps_values_and_attributes(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "sod/default",
        "case.discretization.spatial.grid=[16]",
        tmp_path=tmp_path,
        steps=12,
    )
    values = _with_unit_chunks(path)
    with h5py.File(path, "r") as f:
        before_attrs = {name: dict(f[name].attrs) for name in values}
        before_max = {name: f[name].maxshape for name in values}
        before_field = f["observables/density"][...]
        assert all(f[name].chunks[0] == 1 for name in values)

    assert rechunk_time_series(path) == len(values) > 0

    with h5py.File(path, "r") as f:
        for name, data in values.items():
            assert f[name].chunks == h5_chunks_for_time_slab_writes(data.shape), name
            assert f[name].maxshape == before_max[name], name
            assert dict(f[name].attrs) == before_attrs[name], name
            np.testing.assert_array_equal(f[name][...], data)
        np.testing.assert_array_equal(f["observables/density"][...], before_field)
        assert f["observables/density"].chunks[2] == 1
    assert rechunk_time_series(path) == 0
