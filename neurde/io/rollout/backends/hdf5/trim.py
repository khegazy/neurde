# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shrinking of rollout HDF5 datasets along time after finite-volume runs.

The file holds ``trim_rollout_time_axis`` and the helpers that find the time axis and
the time-series datasets of a rollout file.

``grow.py`` and ``dataset_creation.py`` import the helpers, and ``writer.py`` calls the
trim. The grow and the trim share the helpers, so they share one concern. The file stays
separate from ``compact.py``, which copies the whole file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import h5py

from neurde.io.rollout.contract import TIME_SERIES_DISK_GROUPS


def time_axis_index(shape: tuple[int, ...]) -> int | None:
    """
    Return the index of the time axis of a rollout dataset shape.

    The axis is 0 for a per-step series, which is 1-D ``(T,)`` or a vector per step
    ``(T, D)``. It is 2 for a field of three or more axes, ``(B, C, T, ...)``.

    Args:
        shape: The shape of the dataset.

    Returns:
        The axis index, or ``None`` when the shape has no axis.
    """
    if len(shape) in (1, 2):
        return 0
    if len(shape) >= 3:
        return 2
    return None


def time_axis_is_resizable(dset: h5py.Dataset, axis: int) -> bool:
    """
    Tell whether a dataset can change the length of an axis.

    Args:
        dset: The dataset.
        axis: The axis index.

    Returns:
        ``True`` if the maximum size of the axis is unlimited.
    """
    maxshape = dset.maxshape
    if maxshape is None:
        return False
    return maxshape[axis] is None


def iter_rollout_datasets(h5file: h5py.File) -> Iterator[tuple[str, h5py.Dataset]]:
    """
    Iterate over every dataset under a time-series group of the rollout layout.

    Args:
        h5file: The open rollout file.

    Yields:
        The path and the dataset of each time-series dataset.
    """
    for name in TIME_SERIES_DISK_GROUPS:
        node = h5file.get(name)
        if isinstance(node, h5py.Dataset):
            yield name, node
        elif isinstance(node, h5py.Group):
            yield from _iter_group_datasets(node, name)


def _iter_group_datasets(
    group: h5py.Group, prefix: str
) -> Iterator[tuple[str, h5py.Dataset]]:
    for name, node in group.items():
        path = f"{prefix}/{name}"
        if isinstance(node, h5py.Dataset):
            yield path, node
        elif isinstance(node, h5py.Group):
            yield from _iter_group_datasets(node, path)


def trim_rollout_time_axis(
    h5file: h5py.File,
    new_time_length: int,
    *,
    log: Callable[[str], Any] | None = None,
) -> int:
    """
    Drop the unused trailing time slots of the rollout datasets.

    The initial-condition group is not trimmed. A dataset with an unlimited time-axis
    ``maxshape`` shrinks in place with ``resize``. A fixed-size dataset stays unchanged,
    because reloading it needs a full-array read, which is unsafe for large finite-volume
    rollouts. The used slots remain in the rollout metadata.

    Args:
        h5file: The open rollout file.
        new_time_length: The time-axis length to keep, in slots. A value of 0 or less
            changes nothing.
        log: A callable that takes one message string, or ``None`` for no logging. The
            function reports each fixed-size dataset it skips.

    Returns:
        The number of datasets resized.
    """
    if new_time_length <= 0:
        return 0
    trimmed = 0
    for path, dset in list(iter_rollout_datasets(h5file)):
        shape = tuple(int(s) for s in dset.shape)
        axis = time_axis_index(shape)
        if axis is None:
            continue
        current = shape[axis]
        if current <= new_time_length:
            continue
        if time_axis_is_resizable(dset, axis):
            new_shape = list(shape)
            new_shape[axis] = new_time_length
            dset.resize(tuple(new_shape))
            trimmed += 1
            continue
        if log is not None:
            log(
                f"skip HDF5 trim for fixed-size {path} (shape={shape}); "
                "used slots are recorded in rollout metadata"
            )
    return trimmed


def rollout_time_axis_length(h5file: h5py.File) -> int | None:
    """
    Return the time-axis length of the first rollout dataset.

    Args:
        h5file: The open rollout file.

    Returns:
        The length in slots, or ``None`` when no rollout dataset has a time axis.
    """
    for _path, dset in iter_rollout_datasets(h5file):
        shape = tuple(int(s) for s in dset.shape)
        axis = time_axis_index(shape)
        if axis is not None:
            return shape[axis]
    return None
