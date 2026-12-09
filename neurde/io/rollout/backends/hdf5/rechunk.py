# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rewrite of the per-step series of a rollout HDF5 file into blocks of time slots.

The file provides ``rechunk_time_series``. It applies the chunk rule of
``dataset_creation.h5_chunks_for_time_slab_writes`` to a file that holds one slot for
each chunk of its series. A reader scans such a series with one read for each step,
which is slow on a parallel file system.

``scripts/rechunk_rollout_series.py`` calls it. It is a separate file because it
rewrites datasets of one closed file in place, where ``compact.py`` copies the whole
file and ``trim.py`` and ``grow.py`` only resize.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import h5py
from h5py import h5d, h5s

from neurde.io.rollout.backends.hdf5.dataset_creation import (
    h5_chunks_for_time_slab_writes,
)
from neurde.io.rollout.backends.hdf5.trim import iter_rollout_datasets

REPLACEMENT_SUFFIX = ".rechunked"
"""The suffix of the dataset that holds the new copy until it takes the place of the old."""


def rechunk_time_series(
    path: os.PathLike[str] | str,
    *,
    log: Callable[[str], Any] | None = None,
) -> int:
    """
    Rewrite the per-step series of a rollout file with blocks of time slots as chunks.

    A series is a 1-D dataset ``(T,)`` or a vector per step ``(T, D)`` of a time-series
    group, such as ``time/time_index`` or an obstacle position. The function reads each
    series whole, creates a dataset with the chunk shape of
    :func:`~neurde.io.rollout.backends.hdf5.dataset_creation.h5_chunks_for_time_slab_writes`,
    and puts it in the place of the old one. The new dataset keeps the type, the maximum
    shape, the filters and the attributes. A series that already has that chunk shape
    stays as it is. A field is not touched.

    The chunks of the old datasets stay in the file as unused space. It is 8 bytes for
    each slot. ``compact_hdf5_file`` reclaims it.

    Args:
        path: Path of the rollout HDF5 file. No other process has it open.
        log: A callable that takes one message string, or ``None`` for no logging. The
            function reports each series that it rewrites.

    Returns:
        The number of series rewritten.
    """
    rewritten = 0
    with h5py.File(path, "r+") as handle:
        for name, old in list(iter_rollout_datasets(handle)):
            if old.ndim not in (1, 2):
                continue
            chunks = h5_chunks_for_time_slab_writes(tuple(old.shape))
            if chunks is None or old.chunks == chunks:
                continue
            old_chunks = old.chunks
            values = old[...]
            attrs = dict(old.attrs)
            plist = old.id.get_create_plist()
            plist.set_chunk(chunks)
            maxshape = tuple(h5s.UNLIMITED if m is None else m for m in old.maxshape)
            temporary = f"{name}{REPLACEMENT_SUFFIX}"
            new = h5py.Dataset(
                h5d.create(
                    handle.id,
                    temporary.encode(),
                    old.id.get_type(),
                    h5s.create_simple(old.shape, maxshape),
                    dcpl=plist,
                )
            )
            new[...] = values
            for key, value in attrs.items():
                new.attrs[key] = value
            del handle[name]
            handle.move(temporary, name)
            rewritten += 1
            if log is not None:
                log(f"rechunked {name}: {old_chunks} -> {chunks}")
    return rewritten
