# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarsen Dask or numpy arrays by block means along space and time.

The module holds the box filter, the time windows, and the ``last``, ``center`` and
``mean`` time reductions. The block mean itself is `neurde.utils.blocks.block_mean`.

It is separate because ``spectral.py``, ``porous.py``, ``apply.py`` and both store
backends import it, and it imports none of them.
"""

from __future__ import annotations

from collections.abc import Sequence

import dask.array as da
import numpy as np

from neurde.config.task_models import TimeMethod
from neurde.fields import RolloutAxes
from neurde.utils.blocks import block_mean


def window_frame(window_length: int, method: TimeMethod) -> int:
    """
    Return the index of the frame that ``last`` or ``center`` picks in a window.

    Args:
        window_length: Number of fine steps in the window.
        method: ``last`` picks the final frame. Any other method picks the middle frame.

    Returns:
        The index of the frame inside the window.
    """
    return window_length - 1 if method == "last" else window_length // 2


def spatial_block_factors(
    spatial_sizes: Sequence[int], targets: Sequence[int]
) -> list[int]:
    """
    Compute the block size of each spatial axis from the fine and coarse sizes.

    Args:
        spatial_sizes: Number of fine cells along each spatial axis.
        targets: Number of coarse cells along each spatial axis.

    Returns:
        The block size of each axis: ``round(size / target)``, at least 1.

    Raises:
        ValueError: If the two lengths differ, a target is not positive, or a size is
            not divisible by its block size.
    """
    if len(spatial_sizes) != len(targets):
        raise ValueError(
            f"spatial sizes {tuple(spatial_sizes)} and targets {tuple(targets)} "
            "must have the same length"
        )
    factors: list[int] = []
    for size, target in zip(spatial_sizes, targets, strict=True):
        if target <= 0:
            raise ValueError(f"target spatial size must be positive, got {target}")
        factor = max(1, round(size / target))
        if size % factor != 0:
            raise ValueError(
                f"spatial size {size} is not divisible by coarsen factor {factor} "
                f"(target={target})"
            )
        factors.append(factor)
    return factors


def coarsen_axes(
    dims: RolloutAxes,
    spatial_factors: Sequence[int],
    temporal_factor: int,
    *,
    include_time: bool,
) -> dict[int, int]:
    """
    Map the axes that a coarsening averages to their block sizes.

    Args:
        dims: The rollout axes.
        spatial_factors: Block size along each spatial axis.
        temporal_factor: Block size along time.
        include_time: Whether the time axis is averaged.

    Returns:
        The block size by axis index. An axis with block size 1 is absent.
    """
    axes = {
        axis: factor
        for axis, factor in zip(dims.X, spatial_factors, strict=True)
        if factor > 1
    }
    if include_time and temporal_factor > 1:
        axes[dims.T] = temporal_factor
    return axes


def box_coarsen(
    arr: da.Array | np.ndarray,
    dims: RolloutAxes,
    spatial_factors: Sequence[int],
    temporal_factor: int,
    *,
    targets_spatial: Sequence[int] | None = None,
    time_method: TimeMethod = "mean",
    ignore_unrecorded: bool = False,
) -> da.Array:
    """
    Block-mean coarsen along space, and along time by ``time_method``.

    The function runs on the CPU with Dask or numpy. ``last`` and ``center`` pick one
    frame of each window of ``temporal_factor`` steps, the spatially filtered state at
    that step. ``mean`` averages the window.

    Args:
        arr: The field, with the rollout axes.
        dims: The rollout axes.
        spatial_factors: Block size along each spatial axis.
        temporal_factor: Number of fine steps in each window.
        targets_spatial: Number of coarse cells along each spatial axis. None keeps
            every cell. A number trims the output to that many cells.
        time_method: Which frame a window gives: ``last``, ``center`` or ``mean``.
        ignore_unrecorded: With ``mean``, skip the frames that a thinned rollout left at
            the fill value (NaN). A window then averages the frames it recorded.

    Returns:
        The coarse field, as a Dask array.
    """
    data = da.asarray(arr)
    averaging_time = time_method == "mean"
    mean = np.nanmean if ignore_unrecorded and averaging_time else np.mean
    t_axis = dims.T

    def _coarsen(block: da.Array, axes: dict[int, int]) -> da.Array:
        if temporal_factor > 1 and not averaging_time and t_axis in axes:
            n_windows = block.shape[t_axis] // temporal_factor
            first = window_frame(temporal_factor, time_method)
            picked: list[slice] = [slice(None)] * block.ndim
            picked[t_axis] = slice(first, n_windows * temporal_factor, temporal_factor)
            block, axes = (
                block[tuple(picked)],
                {a: f for a, f in axes.items() if a != t_axis},
            )
        if not axes:
            return block
        out = block_mean(block, axes, mean)
        if targets_spatial is None:
            return out
        slicer: list[slice] = [slice(None)] * out.ndim
        for axis, target in zip(dims.X, targets_spatial, strict=True):
            slicer[axis] = slice(0, target)
        return out[tuple(slicer)]

    return _coarsen(
        data,
        coarsen_axes(dims, spatial_factors, temporal_factor, include_time=True),
    )


def coarse_time_windows(n_time: int, temporal_factor: int) -> list[slice]:
    """
    List the fine-grid time slices, one for each coarse frame.

    The windows hold whole steps and start at the first step. The initial condition is
    not a slot of the time axis. A partial window at the end makes no frame.

    Args:
        n_time: Number of fine time steps.
        temporal_factor: Number of fine steps in each window. A value below 1 counts as
            1.

    Returns:
        One slice for each window.
    """
    tf = max(1, temporal_factor)
    windows: list[slice] = []
    start = 0
    while start + tf <= n_time:
        windows.append(slice(start, start + tf))
        start += tf
    return windows


def reduce_time_array(
    values: np.ndarray,
    temporal_factor: int,
    method: TimeMethod,
) -> np.ndarray:
    """
    Reduce an array along its first (time) axis.

    The array is a 1-D clock, or a static image with time moved to the front. The caller
    handles ``time_index``.

    Args:
        values: The array, with time as the first axis.
        temporal_factor: Number of fine steps in each window.
        method: Which entry a window gives: ``last``, ``center`` or the NaN-skipping
            ``mean``.

    Returns:
        The reduced array. A factor of 1 gives a copy. Otherwise it has
        ``len(values) // temporal_factor`` entries along the first axis.
    """
    return _reduce_tail(np.asarray(values), temporal_factor, method)


def _reduce_tail(
    data: np.ndarray, temporal_factor: int, method: TimeMethod
) -> np.ndarray:
    factor = max(1, temporal_factor)
    if factor == 1:
        return np.array(data, copy=True)
    length = (data.shape[0] // factor) * factor
    windowed = data[:length].reshape(length // factor, factor, *data.shape[1:])
    if method != "mean":
        return windowed[:, window_frame(factor, method)]
    return np.nanmean(windowed, axis=1)
