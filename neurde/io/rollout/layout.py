# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The functions that map in-code names to the disk layout of a grouped rollout.

The file holds the disk paths of the grouped, paired, time and initial-condition leaves,
the layout profiles, the stacking of frames into the ``(B, C, T, *grid)`` layout and the
minimal discretization of a synthetic export. The two backends, the readers and the data
pipeline share it, so no backend defines a path that the other must repeat.

`contract.py` holds the group names and this file holds the functions that use them.
This file also imports `neurde.fields.constants`, which `contract.py` does not.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Literal

import numpy as np

from neurde.config.common.discretization import (
    DiscretizationConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.fields.constants import CATALOG_PARTITIONS, TIME_KEYS
from neurde.io.rollout.contract import (
    BOUNDARY_DISK_GROUP,
    DISTS_DISK_GROUP,
    FORCING_DISK_GROUP,
    IC_ROOT,
    MESOSCOPIC_DISK_GROUP,
    OBSERVABLES_DISK_GROUP,
    OBSTACLES_DISK_GROUP,
    TIME_DISK_GROUP,
)
from neurde.utils.dict_utils import walk_nested_leaves
from neurde.utils.validate import require_choice

LayoutProfile = Literal["single", "paired"]
PairedSide = Literal["pred", "target"]

SIMULATION_CONFIG_FILE = "config.yaml"
"""The file that a run's resolved config is saved to, beside its rollout."""


def time_disk_path(key: str) -> str:
    """
    Return the disk path of a ``TIME_KEYS`` leaf under ``time/``.

    Args:
        key: A time key. The function rejects any other name with a ``ValueError``.

    Returns:
        The disk path.
    """
    require_choice("time key", key, TIME_KEYS)
    return f"{TIME_DISK_GROUP}/{key}"


TIME_DISK_PATHS = frozenset(time_disk_path(key) for key in TIME_KEYS)

# Where each in-code source dict lands on disk. `dists` nests under `mesoscopic`
# and a time key is remapped, so both are handled before this map is consulted.
_SOURCE_DISK_GROUPS: dict[str, str] = {
    "dists": DISTS_DISK_GROUP,
    "mesoscopic": MESOSCOPIC_DISK_GROUP,
    "observables": OBSERVABLES_DISK_GROUP,
    "forcing": FORCING_DISK_GROUP,
    "obstacles": OBSTACLES_DISK_GROUP,
    "boundary": BOUNDARY_DISK_GROUP,
}

LAYOUT_PROFILES: tuple[LayoutProfile, ...] = ("single", "paired")
PAIRED_SIDES: tuple[PairedSide, ...] = ("pred", "target")


def grouped_disk_path(source: str, key: str) -> str:
    """
    Map an in-code dict name and a key to its grouped rollout disk path.

    A time key in ``observables`` goes to ``time/``. A name that is not a known source
    dict raises a ``ValueError``.

    Args:
        source: The name of the source dict, such as ``observables`` or ``dists``.
        key: The name of the leaf.

    Returns:
        The disk path.
    """
    require_choice("source dict", source, CATALOG_PARTITIONS)
    if source == "dists":
        return f"{DISTS_DISK_GROUP}/{key}"
    if source == "observables" and key in TIME_KEYS:
        return time_disk_path(key)
    return f"{_SOURCE_DISK_GROUPS[source]}/{key}"


def paired_disk_path(source: str, key: str, side: PairedSide) -> str:
    """
    Return the disk path of one side of a paired (eval-forecast) field.

    Time keys are shared. Use :func:`grouped_disk_path` for them and not this function.

    Args:
        source: The name of the source dict.
        key: The name of the leaf. It is not a time key.
        side: ``pred`` or ``target``.

    Returns:
        The disk path.

    Raises:
        ValueError: If *key* is a time key.
    """
    if key in TIME_KEYS:
        raise ValueError(
            f"Time key {key!r} is shared under time/; use grouped_disk_path, "
            "not paired_disk_path."
        )
    require_choice("paired side", side, PAIRED_SIDES)
    return f"{grouped_disk_path(source, key)}/{side}"


def stack_field_time_series(frames: Iterable[np.ndarray]) -> np.ndarray:
    """
    Stack per-step field frames into the grouped ``(B, C, T, *grid)`` layout.

    Each frame is ``(C, *spatial)``. A frame that is one rank lower, a pure spatial one,
    gets a channel axis of length 1.

    Args:
        frames: The frames in time order.

    Returns:
        The array, with shape ``(1, C, T, *spatial)``.

    Raises:
        ValueError: If there is no frame, a frame is 0-D or the ranks of the frames are
            inconsistent.
    """
    arrays = [np.asarray(frame) for frame in frames]
    if not arrays:
        raise ValueError("stack_field_time_series requires at least one frame")
    if any(arr.ndim == 0 for arr in arrays):
        raise ValueError("cannot stack scalar (0-d) frames")

    max_ndim = max(arr.ndim for arr in arrays)
    aligned: list[np.ndarray] = []
    for arr in arrays:
        if arr.ndim == max_ndim - 1:
            arr = arr[None, ...]
        elif arr.ndim != max_ndim:
            raise ValueError(
                f"inconsistent frame ranks in time series: {[a.shape for a in arrays]}"
            )
        aligned.append(arr)
    stacked = np.stack(aligned, axis=1)  # (C, T, *spatial)
    return stacked[None, ...]  # (1, C, T, *spatial)


def ic_disk_path(source: str, key: str) -> str:
    """
    Return the disk path of the initial-condition slot of a variable.

    Args:
        source: The name of the source dict.
        key: The name of the leaf.

    Returns:
        The disk path under ``initial_conditions/``.
    """
    return f"{IC_ROOT}/{grouped_disk_path(source, key)}"


def walk_mesoscopic_paths(
    meso: dict[str, Any],
    prefix: str = "mesoscopic",
) -> Iterator[tuple[str, Any]]:
    """
    Yield the disk path and the value of every leaf in a ``mesoscopic`` dict.

    A nested sub-dict maps to a nested path. For example, ``mesoscopic["dists"]["F"]``
    maps to ``mesoscopic/dists/F``.

    Args:
        meso: The ``mesoscopic`` dict. An empty dict yields nothing.
        prefix: The first part of every path.

    Yields:
        A tuple of the disk path and the leaf value.
    """
    if not meso:
        return
    for path, val in walk_nested_leaves(meso):
        yield "/".join((prefix, *path)), val


def discretization_for_rollout_export(
    spatial_shape: tuple[int, ...] | list[int],
    num_time_steps: int,
) -> DiscretizationConfig:
    """
    Build the minimal discretization metadata of a synthetic or debug rollout export.

    The cell size and the time step are 1, and the unit is ``-``.

    Args:
        spatial_shape: The cells along each axis.
        num_time_steps: The number of time steps.

    Returns:
        The discretization.
    """
    spatial = list(spatial_shape)
    return DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(
            grid=spatial,
            resolution=1.0,
            length=[float(dim) for dim in spatial],
            unit="-",
        ),
        temporal=TemporalDiscretizationConfig(
            grid=num_time_steps,
            resolution=1.0,
            length=float(num_time_steps),
            unit="-",
        ),
    )
