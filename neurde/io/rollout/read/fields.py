# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The field slab extraction from the storage of a grouped rollout handle.

The file extracts a scalar or a vector slab at a time index and resolves a time index.
It also reads the time values and rebuilds the discretization of a handle.

``read/grouped.py``, ``read/paired.py`` and ``neurde.viz.rollout.snapshot`` import it. It
sits below the reader classes, so both readers extract from an HDF5 file and from an
in-memory handle in the same way.
"""

from __future__ import annotations

import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR
from neurde.io.rollout.discretization_metadata import (
    discretization_from_attr_text,
    load_discretization_from_attrs,
)
from neurde.io.rollout.layout import time_disk_path
from neurde.io.rollout.read.file import InMemoryRolloutFile
from neurde.io.rollout.read.paths import (
    RolloutHandle,
    grouped_dataset_path,
    observable_dataset_path,
)


def extract_vector_slab_from_handle(
    handle: RolloutHandle,
    field: str,
    time_index: int,
    *,
    sim: int = 0,
) -> np.ndarray:
    """
    Load a vector observable slab ``(C, *spatial)`` at a time index.

    Unlike :func:`extract_slab_from_handle`, this function keeps the channel axis. A
    caller can then use the full velocity or magnetic field for spectral diagnostics.

    Args:
        handle: The open rollout handle.
        field: The observable name.
        time_index: The position on the time axis.
        sim: The trajectory index in a multi-sim file.

    Returns:
        The slab as a float64 array.
    """
    path = observable_dataset_path(handle, field)
    return np.asarray(handle[path][sim, :, time_index], dtype=np.float64)


def extract_slab_from_handle(
    handle: RolloutHandle,
    field: str,
    time_index: int,
    *,
    sim: int = 0,
    channel: int = 0,
    source: str = "observables",
) -> np.ndarray:
    """
    Load one field slab ``(*spatial)`` at a time index.

    Args:
        handle: The open rollout handle.
        field: The field name in *source*.
        time_index: The position on the time axis.
        sim: The trajectory index in a multi-sim file.
        channel: The component along the channel axis.
        source: The partition of the field, such as ``observables``.

    Returns:
        The slab as a float64 array.
    """
    path = grouped_dataset_path(handle, source, field)
    return np.asarray(handle[path][sim, channel, time_index], dtype=np.float64)


def resolve_time_index(n_times: int, time_index: int) -> int:
    """
    Turn a time index that can be negative into a position on the time axis.

    Args:
        n_times: The length of the time axis.
        time_index: The time index. A negative value counts from the end.

    Returns:
        The index in the range 0 to ``n_times - 1``.

    Raises:
        IndexError: If the index is outside the time axis.
    """
    idx = time_index
    if idx < 0:
        idx = n_times + idx
    if idx < 0 or idx >= n_times:
        raise IndexError(f"time_index {time_index} out of range for T={n_times}")
    return idx


def read_time_values_from_handle(
    handle: RolloutHandle,
    n_times: int,
    *,
    channel: str = "physical",
) -> np.ndarray:
    """
    Read the values of the time axis from a rollout handle.

    If the handle has no physical time, the function returns the step indices. A time
    array longer than *n_times* is cut to *n_times*.

    Args:
        handle: The open rollout handle.
        n_times: The length of the time axis.
        channel: ``"physical"`` for the elapsed time or ``"convection"`` for the
            dimensionless convective time.

    Returns:
        The time values as a float64 array of length *n_times*.

    Raises:
        KeyError: If *channel* is ``"convection"`` and the handle has no convective
            time.
    """
    key = "time_convection" if channel == "convection" else "time"
    path = time_disk_path(key)
    if path not in handle:
        if channel == "convection":
            raise KeyError(path)
        return np.arange(n_times, dtype=np.float64)
    times = np.asarray(handle[path][:], dtype=np.float64).reshape(-1)
    if times.shape[0] != n_times:
        times = times[:n_times]
    return times


def discretization_from_handle(handle: RolloutHandle) -> DiscretizationConfig:
    """
    Rebuild the discretization stored in the attributes of a rollout handle.

    Args:
        handle: The open rollout handle.

    Returns:
        The discretization of the run.

    Raises:
        KeyError: If the handle has no ``discretization`` attribute.
    """
    if isinstance(handle, InMemoryRolloutFile):
        raw = handle.attrs.get(DISCRETIZATION_ATTR)
        if raw is None:
            raise KeyError("Missing discretization attribute on rollout file")
        return discretization_from_attr_text(raw)
    if DISCRETIZATION_ATTR not in handle.attrs:
        raise KeyError("Missing discretization attrs on rollout file")
    return load_discretization_from_attrs(handle)
