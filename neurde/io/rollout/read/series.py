# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The loaders of full observable time series from grouped rollout files.

The file loads the whole series of a field, or one time slice of it, from an HDF5 or BP
rollout in one call.

``neurde.io.rollout.marginals`` and the package exports import it. The readers in
``grouped.py`` take one slab at a time, so the whole-series loaders stay separate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.paths import grouped_dataset_path

_TIME_AXIS = 2


def observable_time_axis(data: np.ndarray) -> int:
    """
    Return the time axis of a grouped rollout field.

    The layout is ``(B, C, T, *spatial)``, so the axis is 2. An array of two axes or
    fewer has its last axis as the time axis.

    Args:
        data: The field array.

    Returns:
        The index of the time axis.
    """
    if data.ndim <= _TIME_AXIS:
        return max(0, data.ndim - 1)
    return _TIME_AXIS


def load_observable_at_time_index(
    path: Path,
    field: str,
    time_index: int,
    *,
    source: str = "observables",
) -> np.ndarray:
    """
    Load one time slice ``(B, C, *spatial)`` of a grouped rollout field.

    Prefer this function over ``load_observable_series(...)`` followed by ``[..., t]``.
    For 2D fields the on-disk layout is ``(B, C, T, y, x)``, so ellipsis indexing
    selects a spatial index on the last axis and not time.

    Args:
        path: Path of the rollout file.
        field: The field name in *source*.
        time_index: The time index, counted from 0.
        source: The partition of the field.

    Returns:
        The slice of the array at the time axis.
    """
    data = load_observable_series(path, field, source=source)
    axis = observable_time_axis(data)
    sl: list[slice | int] = [slice(None)] * data.ndim
    sl[axis] = time_index
    return data[tuple(sl)]


def load_observable_series(
    path: Path,
    field: str,
    *,
    max_time_steps: int | None = None,
    source: str = "observables",
) -> np.ndarray:
    """
    Load a grouped field from an HDF5 or BP rollout.

    The array has the on-disk shape. The function can truncate it along the time axis,
    which is axis 2 of the grouped layout.

    Args:
        path: Path of the rollout file.
        field: The field name in *source*.
        max_time_steps: The number of time slots to keep, or ``None`` for all.
        source: The name of the grouped partition.

    Returns:
        The numpy array.
    """
    handle = open_rollout_file(path)
    try:
        ds_path = grouped_dataset_path(handle, source, field)
        data = np.asarray(handle[ds_path][...])
    finally:
        handle.close()

    if max_time_steps is not None and data.ndim > _TIME_AXIS:
        sl = [slice(None)] * data.ndim
        sl[_TIME_AXIS] = slice(None, max_time_steps)
        data = data[tuple(sl)]
    return data


__all__ = [
    "load_observable_at_time_index",
    "load_observable_series",
    "observable_time_axis",
]
