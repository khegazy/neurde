# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/scan.py`: which time slots of a rollout file hold a frame."""

from __future__ import annotations

import numpy as np
import pytest
from neurde.io.rollout.scan import last_written_index_from_observable_scan


def _observable(written: int) -> np.ndarray:
    values = np.full((1, 1, 5, 3), np.nan)
    values[:, :, :written] = 1.0
    return values


@pytest.mark.parametrize(
    ("written", "last"), [(0, -1), (1, 0), (3, 2), (5, 4)], ids=str
)
def test_the_last_written_index_tells_nothing_written_from_slot_zero_written(
    written: int, last: int
) -> None:
    assert (
        last_written_index_from_observable_scan(_observable(written), sim=0, n_alloc=5)
        == last
    )
