# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarsen one fine time window to a single coarse frame.

``coarsen_window`` calls ``box_coarsen`` or ``spectral_cutoff_coarsen`` according to the
filter name.

It is separate because it sits above both filters. ``box.py`` cannot hold it, because
``spectral.py`` already imports ``box.py`` and the import would form a cycle. Both store
backends call it.
"""

from __future__ import annotations

from collections.abc import Sequence

import dask.array as da
import numpy as np

from neurde.config.task_models import TimeMethod
from neurde.data.coarse_graining.ops.box import box_coarsen, window_frame
from neurde.data.coarse_graining.ops.spectral import spectral_cutoff_coarsen
from neurde.fields import RolloutAxes


def coarsen_window(
    arr: np.ndarray,
    dims: RolloutAxes,
    *,
    filter_name: str,
    spatial_factors: Sequence[int],
    targets_spatial: Sequence[int],
    time_method: TimeMethod,
) -> np.ndarray:
    """
    Coarsen one fine time window to a single coarse frame.

    For ``last`` and ``center`` the function first picks one frame of the window. For
    ``mean`` it averages the window.

    Args:
        arr: One fine time window of a field, with the rollout axes. The ``T`` axis
            holds the window.
        dims: The rollout axes.
        filter_name: ``box`` or ``spectral_cutoff``.
        spatial_factors: Fine cells in each coarse cell along each spatial axis. The box
            filter reads them.
        targets_spatial: Cells of the coarse grid along each spatial axis.
        time_method: Which frame the window gives: ``last``, ``center`` or ``mean``.

    Returns:
        The coarse frame, with the rollout axes and a ``T`` axis of length 1.

    Raises:
        ValueError: If ``filter_name`` is not ``box`` or ``spectral_cutoff``.
    """
    data = np.asarray(arr)
    window_tf = int(data.shape[dims.T])
    if time_method != "mean":
        picked = window_frame(window_tf, time_method)
        data = np.take(data, [picked], axis=dims.T)
        window_tf = 1
    source = da.from_array(data, chunks=data.shape)
    if filter_name == "spectral_cutoff":
        coarse = spectral_cutoff_coarsen(
            source,
            dims,
            targets_spatial,
            window_tf,
            time_method=time_method,
        )
    elif filter_name == "box":
        coarse = box_coarsen(
            source,
            dims,
            spatial_factors,
            window_tf,
            targets_spatial=targets_spatial,
            time_method=time_method,
        )
    else:
        raise ValueError(f"Unknown filter {filter_name!r}")
    return np.asarray(coarse.compute())
