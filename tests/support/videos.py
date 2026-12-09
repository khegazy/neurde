# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Reading the label bars of a video frame, for the tests of what a video writes.

A bar is the ``(LABEL_BAR_PX, width, 3)`` strip of one row of panels (or the header of a
frame); its text is every pixel that is not the bar's background.
"""

from __future__ import annotations

import numpy as np
from neurde.viz.video import LABEL_GREY

# A pixel further than this from the background grey (any channel) is text.
INK_THRESHOLD = 12


def ink_extents(bar: np.ndarray, cells: int) -> list[tuple[int, int, int, int] | None]:
    """The text of each of ``cells`` equal cells of ``bar``, as ``(first column, last
    column, first row, last row)`` within the cell (``None`` for a cell with no
    text)."""
    width = bar.shape[1] // cells
    extents: list[tuple[int, int, int, int] | None] = []
    for cell in range(cells):
        pixels = bar[:, cell * width : (cell + 1) * width].astype(np.int64)
        rows, cols = np.nonzero(np.abs(pixels - LABEL_GREY).max(axis=2) > INK_THRESHOLD)
        extents.append(
            None
            if rows.size == 0
            else (int(cols.min()), int(cols.max()), int(rows.min()), int(rows.max()))
        )
    return extents
