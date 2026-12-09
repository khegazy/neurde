# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.approach2_fit`: the parabolic iso-FLOP fit, its
monotone-curve QC flag and its JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

from neurde.campaigns.scaling.analysis.approach2_fit import (
    fit_approach2_from_rows,
    fit_parabola_per_curve,
    load_approach2_fit,
)
from neurde.campaigns.scaling.analysis.plots.prepared import IsoflopCurve, IsoflopPoint
from tests.support.campaigns import sample_rows, width_parabola_curve


def test_parabolic_synthetic_curve_interior_minimum():
    rows = sample_rows()
    fit = fit_approach2_from_rows(rows)
    curve = fit.by_budget()["b1e14"]
    assert curve.a > 0
    assert curve.r_squared > 0.95
    assert curve.qc.qc_pass
    assert 64 <= (curve.vertex_width or 0) <= 256


def test_monotone_curve_flags_qc():
    points = tuple(
        IsoflopPoint(
            cooldown_id=f"w{width}_b1e14",
            width=width,
            budget_label="b1e14",
            flop_budget=1e14,
            n_parameters=50_000 * width,
            global_step=100,
            loss=1e-3 / width,
            cumulative_flops=1e14,
            flop_rel_error=-1e-4,
        )
        for width in [96, 128, 160, 192, 256]
    )
    curve = IsoflopCurve(budget_label="b1e14", flop_budget=1e14, points=points)
    fit = fit_parabola_per_curve(curve)
    assert fit is not None
    assert "monotone_in_loss_vs_params" in fit.qc.qc_flags
    assert not fit.qc.qc_pass


def test_approach2_json_roundtrip(tmp_path: Path):
    rows = sample_rows()
    fit = fit_approach2_from_rows(rows)
    path = tmp_path / "approach2_fit.json"
    path.write_text(json.dumps(fit.to_dict(), indent=2) + "\n")
    loaded = load_approach2_fit(path)
    assert len(loaded.curves) == len(fit.curves)
    assert loaded.curves[0].budget_label == fit.curves[0].budget_label


def test_a_width_axis_fit_puts_its_vertex_on_the_width_and_maps_the_parameter_count():
    fit = fit_parabola_per_curve(width_parabola_curve(), x_axis="log10_width")
    assert fit is not None
    assert math.isclose(fit.vertex_width or 0.0, 200.0, rel_tol=1e-6)
    assert math.isclose(fit.vertex_n_parameters, 1000 * 200**2, rel_tol=1e-6)
    assert fit.qc.qc_pass
