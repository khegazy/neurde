# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.vpnls_fit`: the VPNLS surface fit (the ``scaling``
extra)."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling.analysis.vpnls_fit import fit_surface_from_rows


def test_fit_surface_from_rows_minimal() -> None:
    pytest.importorskip("vpnls")
    rows = []
    base_steps = [100, 200, 300, 400]
    for i, step in enumerate(base_steps):
        rows.append(
            {
                "status": "ok",
                "n_parameters_planned": 100_000 * (i + 1),
                "global_step": step,
                "valid_loss": 0.5 - 0.05 * i,
            }
        )
    fit = fit_surface_from_rows(rows, method="grid", resolution=0.05)
    assert fit.n_points == 4
    assert fit.alpha > 0
    assert fit.beta > 0
