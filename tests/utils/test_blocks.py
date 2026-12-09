# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The block mean: `neurde/utils/blocks.py`.

Where a block starts, what a partial block does, and which axes it coarsens.
"""

from __future__ import annotations

import numpy as np
from neurde.utils.blocks import block_mean


def test_blocks_start_at_the_first_cell_and_a_partial_block_is_dropped() -> None:
    """Seven cells in threes are [0:3] and [3:6]; the seventh belongs to no block, so a
    coarse cell covers the same fine cells whatever is coarsened."""
    line = np.arange(7.0)

    assert block_mean(line, {0: 3}).compute().tolist() == [1.0, 4.0]


def test_only_the_axes_named_are_coarsened() -> None:
    grid = np.arange(12.0).reshape(3, 4)

    coarse = block_mean(grid, {1: 2}).compute()

    assert coarse.tolist() == [[0.5, 2.5], [4.5, 6.5], [8.5, 10.5]]


def test_a_reduction_that_skips_missing_values_ignores_them() -> None:
    line = np.array([1.0, np.nan, 3.0, 5.0])

    assert block_mean(line, {0: 2}, np.nanmean).compute().tolist() == [1.0, 4.0]
