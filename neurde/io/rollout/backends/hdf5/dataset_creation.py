# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The dataset creation that every writer of the grouped HDF5 rollout layout shares.

The file holds the chunk-shape rule ``h5_chunks_for_time_slab_writes`` and
``create_chunked_dataset``, which creates a float64 dataset through the low-level h5py
API. ``hdf5/rechunk.py`` applies the same rule to an existing file. The codec and the level of the compression come from ``compression.py``.

``hdf5/writer.py`` imports it, so the recorder creates its datasets this way.
"""

from __future__ import annotations

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

from neurde.config.components.io import IOConfig
from neurde.io.rollout.backends.hdf5.compression import (
    blosc2_codec_and_level,
    blosc2_filter,
    gzip_level,
)
from neurde.io.rollout.backends.hdf5.trim import time_axis_index
from neurde.runtime.distributed.layout import DomainDecomposition

SERIES_CHUNK_BYTES = 1 << 20
"""
The size of the chunk of a per-step series, in bytes.

HDF5 caches the chunks of a dataset in 1 MiB by default and never caches a larger chunk.
A series that the reader scans whole and then reads one slot at a time needs a chunk
that fits the cache. A larger chunk is read again for every slot.
"""

SERIES_ITEM_BYTES = np.dtype("float64").itemsize
"""The size of one value of a rollout dataset, in bytes."""


def h5_chunks_for_time_slab_writes(
    shape: tuple[int, ...],
    domain_decomposition: DomainDecomposition | None = None,
) -> tuple[int, ...] | None:
    """
    Return the chunk shape of a rollout dataset.

    A field ``(B, C, T, ...)`` has one frame (time slot) per chunk. A thinned rollout
    (``io.save_every_n = N``) records frames N slots apart. A time chunk of N slots
    would then be touched by every frame, and HDF5 would allocate and write all of it.
    The file would be as large as a rollout that recorded every step. With a unit time
    chunk, HDF5 allocates only the recorded frames. The slots in between read as the
    fill value.

    A per-step series is 1-D ``(T,)`` or a vector per step ``(T, D)``, such as the
    position of an obstacle. A slot costs ``8 D`` bytes, so a chunk holds a block of
    slots, as many as fit in ``SERIES_CHUNK_BYTES``, and at most the whole series. A
    reader scans a series whole when it opens a rollout, and a block turns one read for
    each step into one read for each block. A thinned rollout allocates at most the
    size of the series. The slots that a run did not write read as the fill value, as
    in a field.

    Under domain decomposition, the chunk along a sharded axis is the share of one rank
    of the global grid.

    Args:
        shape: The shape of the dataset. The time axis is axis 0 for a series and axis
            2 for a field.
        domain_decomposition: The domain decomposition of the run, or ``None`` for none.

    Returns:
        The chunk shape, or ``None`` when *shape* has no axis.
    """
    if len(shape) in (1, 2):
        width = shape[1] if len(shape) == 2 else 1
        block = SERIES_CHUNK_BYTES // (SERIES_ITEM_BYTES * width)
        return (max(1, min(shape[0], block)), *shape[1:])
    if len(shape) < 3:
        return None
    chunks = list(shape)
    chunks[2] = 1
    dd = domain_decomposition
    if dd is not None and dd.enabled:
        global_grid = tuple(dd.global_grid)
        mesh_shape = tuple(dd.mesh_shape)
        sharded_axes = set(dd.sharded_axes)
        n_spatial = len(global_grid)
        if n_spatial > 0 and len(shape) >= n_spatial:
            spatial_start = len(shape) - n_spatial
            for axis in sharded_axes:
                if axis < 0 or axis >= n_spatial:
                    continue
                chunk_idx = spatial_start + axis
                if len(mesh_shape) == n_spatial and mesh_shape[axis] > 0:
                    axis_chunk = (
                        global_grid[axis] + mesh_shape[axis] - 1
                    ) // mesh_shape[axis]
                else:
                    axis_chunk = shape[chunk_idx]
                chunks[chunk_idx] = max(1, min(axis_chunk, shape[chunk_idx]))
    return tuple(chunks)


def create_chunked_dataset(
    out_file: h5py.File,
    key: str,
    shape_t: tuple[int, ...],
    chunks: tuple[int, ...] | None,
    use_fill_value: bool = False,
    io_cfg: IOConfig | None = None,
    expandable_time_axis: bool = False,
) -> None:
    """
    Create a float64 dataset through the low-level API.

    In parallel HDF5 (MPIO driver), the high-level ``Group.create_dataset`` call with a
    non-default fill value forces ``H5D_ALLOC_TIME_EARLY`` on chunked datasets on
    several common library builds. That physically preallocates every chunk and writes
    the fill value during the call. For a long rollout with tens of thousands of chunks,
    a metadata operation then becomes a multi-minute collective bulk write on Lustre.

    The function avoids this in two ways:

    * It requests ``ALLOC_TIME_INCR``, so chunks materialize on first write.
    * It sets no fill value by default. An unwritten chunk then has the status "not
      allocated" and reads as 0.0, as in a truncated or an older rollout.
      ``io.use_fill_value: true`` restores NaN on read. It can cost eager chunk
      allocation on some HDF5 builds.

    The function creates the parent groups of *key*, because the low-level call does
    not.

    Args:
        out_file: The open HDF5 file.
        key: The dataset path, for example ``mesoscopic/dists/F``.
        shape_t: The shape of the dataset.
        chunks: The chunk shape, or ``None`` for a contiguous dataset.
        use_fill_value: Whether to set a NaN fill value.
        io_cfg: The ``io`` settings that set the compression: ``gzip``, ``deflate`` or
            ``blosc2``, with the level, the shuffle and the Blosc2 codec and pre-filter.
            ``None`` leaves the dataset uncompressed.
        expandable_time_axis: Whether the time axis has an unlimited maximum size, so
            that it can grow.

    Raises:
        ValueError: If compression is requested without chunks, if the method is not
            supported, or if HDF5 fails to create the dataset for lack of a filter.
    """
    dtype = np.dtype("float64")

    dcpl = h5p.create(h5p.DATASET_CREATE)
    compression_method = None if io_cfg is None else io_cfg.compression
    compression_on = compression_method is not None
    if chunks is not None:
        dcpl.set_chunk(tuple(chunks))
        dcpl.set_alloc_time(h5d.ALLOC_TIME_INCR)
    elif compression_on:
        raise ValueError(
            f"HDF5 compression requires chunked datasets; got shape {shape_t} "
            f"with no chunk shape computed for key='{key}'."
        )
    if use_fill_value:
        fill_value = np.array(np.nan, dtype=dtype)
        dcpl.set_fill_value(fill_value)
        dcpl.set_fill_time(h5d.FILL_TIME_IFSET)
    else:
        dcpl.set_fill_time(h5d.FILL_TIME_NEVER)
    if io_cfg is not None and compression_on:
        if compression_method in ("gzip", "deflate"):
            if io_cfg.compression_shuffle:
                dcpl.set_shuffle()
            dcpl.set_deflate(gzip_level(io_cfg))
        elif compression_method == "blosc2":
            cname, clevel = blosc2_codec_and_level(io_cfg)
            b2 = blosc2_filter(
                cname=cname,
                clevel=clevel,
                filters=io_cfg.blosc2_filters,
                shuffle=io_cfg.compression_shuffle,
            )
            dcpl.set_filter(
                b2.filter_id,
                h5py.h5z.FLAG_OPTIONAL,
                tuple(b2.filter_options),
            )
        else:
            raise ValueError(
                "Unsupported HDF5 compression method "
                f"'{compression_method}'. Supported values: none, gzip, deflate, blosc2."
            )

    shape = tuple(shape_t)
    if expandable_time_axis:
        axis = time_axis_index(shape)
        if axis is not None:
            maxshape = list(shape)
            maxshape[axis] = h5s.UNLIMITED
            space_id = h5s.create_simple(shape, tuple(maxshape))
        else:
            space_id = h5s.create_simple(shape)
    else:
        space_id = h5s.create_simple(shape)
    type_id = h5t.py_create(dtype)

    # h5d.create is the low-level HDF5 path that does NOT auto-create
    # parent groups, so we materialise them here for grouped paths
    # (e.g. ``mesoscopic/dists/F``). h5py's ``require_group`` is
    # idempotent and short-circuits if the group already exists.
    if isinstance(key, str) and "/" in key:
        parent = key.rsplit("/", 1)[0]
        out_file.require_group(parent)

    try:
        h5d.create(
            out_file.id,
            key.encode("utf-8") if isinstance(key, str) else key,
            type_id,
            space_id,
            dcpl=dcpl,
        )
    except ValueError as exc:
        if "user callback" in str(exc).lower():
            raise ValueError(
                f"HDF5 failed to create dataset {key!r} with "
                f"compression={compression_method or 'off'!r} "
                f"(shape={shape_t}, chunks={chunks}). This often means "
                "hdf5plugin/Blosc2 is unavailable in this process — "
                "``pip install hdf5plugin`` — or the filter rejected the "
                "chunk layout. Workarounds: ``io.compression: null``, or "
                "``io.expandable_time_axis: false``. "
                f"Original error: {exc}"
            ) from exc
        raise
