# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for :class:`~neurde.fields.RolloutAxes`."""

from __future__ import annotations

import pytest
from neurde.fields import RolloutAxes


def test_rollout_axes_2d() -> None:
    dims = RolloutAxes(2)
    assert dims.B == 0
    assert dims.C == 1
    assert dims.T == 2
    assert dims.X == (3, 4)
    assert dims.ndim == 5
    assert dims.names == ("B", "C", "T", "X0", "X1")


def test_rollout_axes_from_field_shape() -> None:
    dims = RolloutAxes.from_field_shape((1, 3, 10, 64, 64, 32))
    assert dims == RolloutAxes(3)
    assert dims.X == (3, 4, 5)


def test_rollout_axes_rejects_bad_spatial_ndim() -> None:
    with pytest.raises(ValueError, match="spatial_ndim"):
        RolloutAxes(0)


def test_rollout_axes_from_field_shape_rejects_short_rank() -> None:
    with pytest.raises(ValueError, match="too small"):
        RolloutAxes.from_field_shape((1, 3, 10))
