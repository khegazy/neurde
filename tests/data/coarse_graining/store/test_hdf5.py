# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The coarse-graining HDF5 store: `neurde/data/coarse_graining/store/hdf5.py`."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.config.components.io import IOConfig
from neurde.io.rollout.backends.hdf5.compression import h5py_dataset_compression_kwargs


def test_a_blosc2_lz4_dataset_reads_back_what_was_written(tmp_path: Path) -> None:
    """The kwargs the store passes to ``create_dataset`` register a working filter."""
    path = tmp_path / "cg_style.h5"
    values = np.arange(120, dtype=np.float64).reshape(4, 5, 6)
    kwargs = h5py_dataset_compression_kwargs(
        IOConfig(
            compression="blosc2",
            compression_level=4,
            compression_shuffle=False,
            blosc2_cname="lz4",
        )
    )

    with h5py.File(path, "w") as handle:
        handle.create_dataset("d", data=values, chunks=(2, 5, 6), **kwargs)
    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(handle["d"][:], values)


def test_gzip_with_shuffle_carries_the_shuffle_key() -> None:
    kwargs = h5py_dataset_compression_kwargs(
        IOConfig(compression="gzip", compression_level=6, compression_shuffle=True)
    )

    assert kwargs == {"compression": "gzip", "compression_opts": 6, "shuffle": True}


@pytest.mark.parametrize("spelling", [None, "none", "null"])
def test_no_compression_is_an_empty_kwargs_dict(spelling: str | None) -> None:
    assert h5py_dataset_compression_kwargs(IOConfig(compression=spelling)) == {}
