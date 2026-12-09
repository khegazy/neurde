# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Lagrangian marker-weight calibration (neurde/ibm/weights.py)."""

from __future__ import annotations

import pytest
import torch
from neurde.ibm.delta import DELTA_KERNELS
from neurde.ibm.markers import cylinder_surface_markers
from neurde.ibm.weights import calibrate_lagrangian_weights, sprint_error


@pytest.mark.parametrize("kernel", tuple(DELTA_KERNELS))
def test_lagrangian_weight_calibration_sprint_error(kernel: str) -> None:
    """The dense reciprocal solve drives the SPRINT residual to roundoff and beats the
    geometric arc lengths; the row-sum and diagonal approximations stay positive and
    finite (they need not beat the geometric lengths on every curved marker set)."""
    grid = (48, 48)
    pos, ds, _ = cylinder_surface_markers(
        center=[24.0, 24.0],
        radius=8.0,
        spatial_grid=grid,
        device=torch.device("cpu"),
        spacing=1.0,
    )
    weights = {
        method: calibrate_lagrangian_weights(
            pos,
            spatial_grid=grid,
            method=method,
            geometric_delta_s=ds,
            kernel=kernel,
        )
        for method in ("reciprocal", "row_sum", "diagonal")
    }

    err_geometric = sprint_error(pos, ds, spatial_grid=grid, kernel=kernel)
    err_reciprocal = sprint_error(
        pos, weights["reciprocal"], spatial_grid=grid, kernel=kernel
    )
    err_row_sum = sprint_error(
        pos, weights["row_sum"], spatial_grid=grid, kernel=kernel
    )
    err_diagonal = sprint_error(
        pos, weights["diagonal"], spatial_grid=grid, kernel=kernel
    )

    assert float(err_reciprocal.max()) < 1e-4
    assert float(err_reciprocal.max()) < float(err_geometric.max())
    assert float(err_row_sum.max()) < 0.05
    assert torch.all(torch.isfinite(err_diagonal))
    for method_weights in weights.values():
        assert torch.all(method_weights > 0)
