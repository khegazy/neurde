# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The block mean of an array, the one alignment that every coarsening shares.

The acoustic medium of a physics and the coarse-graining operators both average an array
over blocks of cells. They share this file so that a coarse cell covers the same fine
cells in both, and so that a physics does not import the coarse-graining package. It
imports only Dask and numpy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import dask.array as da
import numpy as np


def block_mean(
    arr: da.Array | np.ndarray,
    factors: Mapping[int, int],
    reduction: Callable[..., np.ndarray] = np.mean,
) -> da.Array:
    """
    Average an array over blocks of cells along the named axes.

    Blocks start at the first cell. The function drops a partial block at the end. Every
    coarsening shares this alignment, whether it coarsens a rollout, its initial state
    or the medium of a run. So a coarse cell covers the same fine cells in all of them.

    Args:
        arr: The array to average.
        factors: Block size in cells, by axis index. An axis that is not a key stays
            whole.
        reduction: The function that reduces a block. Pass ``np.nanmean`` to skip
            unrecorded values.

    Returns:
        The block means, as a Dask array.
    """
    return da.coarsen(reduction, da.asarray(arr), dict(factors), trim_excess=True)
