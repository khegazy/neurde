# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The growth of rollout HDF5 datasets along time in adaptive finite-volume runs.

The file provides ``expand_rollout_time_axis``, which resizes every time-series dataset
of a rollout file to a longer time axis.

It pairs with ``trim.py``, which shrinks the axis and provides the helpers that this
file imports. The writer calls it when a run outgrows its allotted time slots. It is a
separate file because it is one file operation, as ``trim.py`` and ``compact.py`` are.
"""

from __future__ import annotations

import h5py

from neurde.io.rollout.backends.hdf5.trim import (
    iter_rollout_datasets,
    time_axis_index,
    time_axis_is_resizable,
)


def expand_rollout_time_axis(h5file: h5py.File, new_time_length: int) -> int:
    """
    Extend the rollout datasets to at least *new_time_length* time slots.

    The datasets are those of the time-series groups. The initial-condition group is not
    among them. Each dataset must have been created with an unlimited time-axis
    ``maxshape``.

    Args:
        h5file: The open rollout file.
        new_time_length: The time-axis length to reach, in slots. A value of 0 or less
            changes nothing.

    Returns:
        The number of datasets resized.

    Raises:
        RuntimeError: If a dataset that needs to grow has a fixed time axis.
    """
    if new_time_length <= 0:
        return 0
    expanded = 0
    for path, dset in list(iter_rollout_datasets(h5file)):
        shape = tuple(int(s) for s in dset.shape)
        axis = time_axis_index(shape)
        if axis is None:
            continue
        current = shape[axis]
        if current >= new_time_length:
            continue
        if not time_axis_is_resizable(dset, axis):
            raise RuntimeError(
                f"Cannot expand rollout dataset {path!r}: time axis is not "
                f"resizable (maxshape={dset.maxshape}). Enable expandable rollout "
                "datasets for adaptive t_end finite-volume gathers."
            )
        new_shape = list(shape)
        new_shape[axis] = new_time_length
        dset.resize(tuple(new_shape))
        expanded += 1
    return expanded
