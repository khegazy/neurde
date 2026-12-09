# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the rollout visualization tests."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from tests.support.rollout_files import rollout_copy


@pytest.fixture
def lbm_2d_y_ramp(lbm_2d: Path, tmp_path: Path) -> Path:
    """The 6 x 4 LBM rollout with ``density = j`` at grid row ``j`` (0 at the lowest
    ``y``, 3 at the highest), whatever the time."""
    path = rollout_copy(lbm_2d, tmp_path / "ramp.h5")
    with h5py.File(path, "a") as handle:
        density = handle["observables/density"]
        density[...] = np.broadcast_to(np.arange(density.shape[-1]), density.shape)
    return path


@pytest.fixture
def lbm_2d_y_parabola(lbm_2d: Path, tmp_path: Path) -> Path:
    """The 6 x 4 LBM rollout with ``density = j**2`` at grid row ``j``, whatever the
    time: its gradient grows with ``y`` (1, 2, 4, 5 in cell heights)."""
    path = rollout_copy(lbm_2d, tmp_path / "parabola.h5")
    with h5py.File(path, "a") as handle:
        density = handle["observables/density"]
        density[...] = np.broadcast_to(np.arange(density.shape[-1]) ** 2, density.shape)
    return path


@pytest.fixture
def legends(monkeypatch: pytest.MonkeyPatch) -> list[list[object]]:
    """The labels of every figure legend drawn while the test runs."""
    drawn: list[list[object]] = []
    legend = Figure.legend

    def recording_legend(
        self: Figure, *, handles: list[Line2D], **kwargs: str | float | bool
    ) -> Legend:
        drawn.append([handle.get_label() for handle in handles])
        return legend(self, handles=handles, **kwargs)  # ty: ignore[no-matching-overload]

    monkeypatch.setattr(Figure, "legend", recording_legend)
    return drawn
