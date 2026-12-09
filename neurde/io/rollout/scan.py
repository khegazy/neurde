# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The scans that find which time slots of a grouped rollout hold a recorded frame.

The functions decode a file attribute, find the time path and the first observable, and
find the last written slot. They work on any `RolloutHandle`.

The read paths of both backends, the lattice attributes and the VTKHDF sidecar import
them. No one backend owns them, so they sit beside the layout.
"""

from __future__ import annotations

import math
from collections.abc import Container
from typing import TYPE_CHECKING

import numpy as np

from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
)
from neurde.io.rollout.layout import grouped_disk_path, time_disk_path

if TYPE_CHECKING:
    from neurde.io.rollout.read.paths import RolloutHandle

TIME_PATHS = (time_disk_path("time"),)


def attr_as_str(value: object | None) -> str | None:
    """
    Decode an HDF5 or ADIOS file attribute to text.

    Args:
        value: The attribute value, or `None` when it is absent.

    Returns:
        The text, or `None` when *value* is `None`.
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def resolve_time_path(file: Container[str]) -> str | None:
    """
    Return the first time path that the file holds.

    Args:
        file: The paths of the file.

    Returns:
        The path, or `None` when the file has no time path.
    """
    for path in TIME_PATHS:
        if path in file:
            return path
    return None


def resolve_first_observable_path(file: RolloutHandle) -> str | None:
    """
    Return the path of the first ``observables/<name>`` dataset on a file.

    Args:
        file: The open rollout handle.

    Returns:
        The path, or `None` when the file has no observable.
    """
    from neurde.io.rollout.read.paths import list_observable_keys

    keys = list_observable_keys(file)
    if not keys:
        return None
    return grouped_disk_path("observables", keys[0])


def allocated_time_slots(file: RolloutHandle) -> int:
    """
    Count the time slots on the main rollout axis.

    The count comes from ``time/`` or, without it, from the first observable.

    Args:
        file: The open rollout handle.

    Returns:
        The number of allocated slots.

    Raises:
        ValueError: If the file has no time series and no observables.
    """
    time_path = resolve_time_path(file)
    if time_path is not None:
        return math.prod(file[time_path].shape)
    obs_path = resolve_first_observable_path(file)
    if obs_path is None:
        raise ValueError("Grouped rollout has no time series and no observables")
    return int(file[obs_path].shape[2])


def last_finite_monotonic_index(times: np.ndarray, n_alloc: int) -> int:
    """
    Find the last index of a time series before it stops being finite and increasing.

    Args:
        times: The time values.
        n_alloc: The number of allocated slots. The scan ignores later values.

    Returns:
        The index, or -1 when the first value is not finite.
    """
    series = np.asarray(times, dtype=np.float64).reshape(-1)[:n_alloc]
    last = -1
    for i, value in enumerate(series):
        if not np.isfinite(value):
            break
        if i > 0 and value < series[i - 1]:
            break
        last = i
    return last


def last_written_index_from_observable_scan(
    observable: np.ndarray,
    *,
    sim: int,
    n_alloc: int,
) -> int:
    """
    Scan the finite slabs along the time axis of an observable array.

    The scan stops at the first slab that is empty or not finite.

    Args:
        observable: The array, shaped ``(B, C, T, *spatial)``.
        sim: The simulation index.
        n_alloc: The number of allocated slots.

    Returns:
        The index of the last finite slab. It is -1 when no slab is finite and for an
        array with fewer than three axes.
    """
    dset = np.asarray(observable)
    if dset.ndim < 3:
        return -1
    n_time = min(int(dset.shape[2]), n_alloc)
    last = -1
    for t_idx in range(n_time):
        slab = np.asarray(dset[sim, 0, t_idx])
        if slab.size == 0 or not np.isfinite(slab).all():
            break
        last = t_idx
    return last


def last_written_index_from_grouped_file(
    file: RolloutHandle,
    *,
    sim: int = 0,
) -> int:
    """
    Find the last written time index of a grouped file.

    The function uses the time series first and falls back to a scan of the first
    observable.

    Args:
        file: The open rollout handle.
        sim: The simulation index.

    Returns:
        The index of the last written slot, or -1 when the file has none.

    Raises:
        ValueError: If the file has no time series and no observables.
    """
    n_alloc = allocated_time_slots(file)

    time_path = resolve_time_path(file)
    if time_path is not None:
        times = np.asarray(file[time_path][:])
        idx = last_finite_monotonic_index(times, n_alloc)
        if idx >= 0:
            return idx

    obs_path = resolve_first_observable_path(file)
    if obs_path is None:
        raise ValueError(
            "Cannot infer last written index: no time series and no observables"
        )
    observable = file[obs_path]
    return last_written_index_from_observable_scan(
        np.asarray(observable[:]), sim=sim, n_alloc=n_alloc
    )


def recorded_time_slots(
    file: RolloutHandle,
    *,
    sim: int = 0,
    time_index: np.ndarray | None = None,
) -> np.ndarray:
    """
    List the time-axis slots of a grouped rollout that hold a recorded frame, ascending.

    A thinned rollout (``io.save_every_n > 1``) records the steps
    ``{1, multiples of k, final}``. An interrupted rollout stops early. The other slots
    keep the fill value, so ``time/time_index`` is finite exactly at the recorded slots.
    Without a time group, the written extent stands in. ``neurde_last_completed_step``
    drops the slots past it.

    Args:
        file: The open rollout handle.
        sim: The simulation index.
        time_index: The values of ``time/time_index``, when the caller has read them,
            so that the file is not read again. ``None`` reads them from *file*.

    Returns:
        The slot indices, ``int64``, at least one.
    """
    n_alloc = allocated_time_slots(file)
    path = time_disk_path("time_index")
    if path in file:
        if time_index is None:
            time_index = np.asarray(file[path][:])
        index = time_index.reshape(-1).astype(np.float64)[:n_alloc]
        slots = np.flatnonzero(np.isfinite(index))
    else:
        slots = np.arange(
            min(n_alloc, last_written_index_from_grouped_file(file, sim=sim) + 1)
        )
    if LAST_COMPLETED_STEP_ATTR in file.attrs:
        step = int(file.attrs[LAST_COMPLETED_STEP_ATTR])
        if step > 0:
            slots = slots[slots < step]
    if slots.size == 0:
        return np.zeros(1, dtype=np.int64)
    return slots.astype(np.int64)
