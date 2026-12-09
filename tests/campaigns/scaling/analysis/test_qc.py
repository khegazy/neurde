# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.qc`: the QC flags on an iso-FLOP curve."""

from __future__ import annotations

import numpy as np
from neurde.campaigns.scaling.analysis.qc import evaluate_isoflop_curve_qc


def test_qc_flop_out_of_band():
    qc = evaluate_isoflop_curve_qc(
        budget_label="b1e14",
        flop_budget=1e14,
        n_parameters=np.array([1e5, 2e5, 3e5]),
        losses=np.array([1e-3, 8e-4, 6e-4]),
        flop_rel_errors=np.array([-0.001, 0.2, -0.001]),
        flop_rel_err_band=0.05,
    )
    assert "flop_out_of_band" in qc.qc_flags
