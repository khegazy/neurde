# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/read/file.py`: backend selection and suffix validation on open."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pytest
from neurde.io.rollout.read.file import (
    ArrayDataset,
    AxisIndex,
    infer_rollout_read_backend,
    open_rollout_file,
)
from tests.support.rollout_files import write_rollout, written_rollout


@pytest.mark.parametrize(
    ("name", "backend"),
    [("out.h5", "hdf5"), ("out.hdf5", "hdf5"), ("out.bp", "adios2")],
)
def test_the_read_backend_follows_the_suffix(name: str, backend: str) -> None:
    assert infer_rollout_read_backend(Path(name)) == backend


def test_an_unknown_suffix_has_no_read_backend() -> None:
    with pytest.raises(ValueError, match="Cannot infer rollout read backend"):
        infer_rollout_read_backend(Path("out.nc"))


def test_an_hdf5_rollout_opens_with_its_datasets(tmp_path: Path) -> None:
    path = write_rollout(tmp_path, with_convection=False)

    handle = open_rollout_file(path, backend="hdf5")
    try:
        assert "observables/density" in handle
    finally:
        handle.close()


@pytest.mark.parametrize(
    ("suffix", "backend"),
    [(".bp", "hdf5"), (".h5", "adios2")],
    ids=["h5_on_bp", "bp_on_h5"],
)
def test_a_backend_refuses_a_file_with_the_other_suffix(
    tmp_path: Path, suffix: str, backend: Literal["hdf5", "adios2"]
) -> None:
    path = tmp_path / f"rollout{suffix}"
    path.touch()

    with pytest.raises(ValueError, match=f"backend='{backend}' requires suffix"):
        open_rollout_file(path, backend=backend)


def test_an_adios2_rollout_is_materialized_into_a_handle(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=2,
        backend="adios2",
    )

    handle = open_rollout_file(path, backend="adios2")
    try:
        assert "observables/density" in handle
    finally:
        handle.close()


@pytest.mark.parametrize(
    "index",
    [
        (0, slice(None), [1, 3]),
        (0, slice(None), slice(1, 3)),
        (Ellipsis, [0, 2]),
        (slice(None), 1, [0, 2], slice(None)),
        ([0, 1], slice(None), 2),
        (1, Ellipsis, 3),
    ],
    ids=str,
)
def test_an_in_memory_dataset_indexes_like_an_hdf5_one(
    tmp_path: Path, index: tuple[AxisIndex, ...]
) -> None:
    """The ``[sim, :, times]`` read of a dataset gives ``(C, times, ...)`` from either
    backend: an integer and a list that a slice separates do not broadcast."""
    data = np.arange(2 * 3 * 4 * 5, dtype=np.float64).reshape(2, 3, 4, 5)
    with h5py.File(tmp_path / "reference.h5", "w") as reference:
        reference.create_dataset("x", data=data)
        want = reference["x"][index]

    got = ArrayDataset(data)[index]

    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_two_lists_select_along_their_own_axes() -> None:
    """HDF5 takes one list per read; the in-memory dataset takes each along its axis."""
    data = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)

    got = ArrayDataset(data)[np.array([0, 1]), Ellipsis, np.array([1, 3])]

    np.testing.assert_array_equal(got, data[np.ix_([0, 1], range(3), [1, 3])])
