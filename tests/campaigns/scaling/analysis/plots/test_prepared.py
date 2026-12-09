# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.plots.prepared`: preparing rows into curves and
tick labels."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling.analysis.plots.isoflop_figure import (
    clip_parabola_for_log,
    parameter_width_tick_labels,
)
from neurde.campaigns.scaling.analysis.plots.prepared import (
    format_flop_budget_short,
    prepare_scaling_plot,
    vpnls_predictions_for_points,
)
from neurde.campaigns.scaling.analysis.vpnls_fit import VpnlsFitResult
from tests.support.campaigns import sample_rows


def test_prepare_scaling_plot_groups_curves():
    prepared = prepare_scaling_plot(sample_rows("power_law"))
    assert len(prepared.isoflop_curves) == 2
    assert len(prepared.width_curves) == 3
    assert len(prepared.qc_rows) == 6
    assert all(len(curve.points) == 3 for curve in prepared.isoflop_curves)
    assert prepared.isoflop_curves[0].budget_label == "b1e14"


def test_prepare_scaling_plot_requires_ok_rows():
    rows = sample_rows("power_law")
    for row in rows:
        row["status"] = "metrics_missing"
    with pytest.raises(ValueError, match="no ok cooldown rows"):
        prepare_scaling_plot(rows)


def test_vpnls_predictions_for_points():
    fit = VpnlsFitResult(
        alpha=0.5,
        beta=0.5,
        E=1e-6,
        A=1.0,
        B=1.0,
        rss=0.0,
        method="grid",
        n_points=3,
        n_parameters_scale=1e6,
        n_steps_scale=1.0,
    )
    rows = sample_rows("power_law")
    prepared = prepare_scaling_plot(rows, fit=fit)
    point = prepared.isoflop_curves[0].points[0]
    pred = vpnls_predictions_for_points(fit, (point,))
    assert pred.shape == (1,)
    assert pred[0] > 0


def test_parameter_width_tick_labels():
    prepared = prepare_scaling_plot(sample_rows("power_law"))
    positions, labels = parameter_width_tick_labels(prepared)
    assert len(positions) == 3
    assert all(label.startswith("w") for label in labels)
    assert all("(" in label and ")" in label for label in labels)


def test_clip_parabola_for_log_masks_nonpositive():
    import numpy as np

    y = clip_parabola_for_log(np.array([1e-3, -1e-4, 1e-2]), np.array([1e-3, 1e-2]))
    assert np.isnan(y[1])


def test_different_budgets_get_different_short_labels() -> None:
    budgets = [1.5e14, 1.51e14, 1.54e14, 1e14, 5e13, 9.96e13, 9.99e13]

    labels = [format_flop_budget_short(budget) for budget in budgets]

    assert len(set(labels)) == len(budgets)
    assert labels[:5] == ["1.5e14", "1.51e14", "1.54e14", "1e14", "5e13"]


def test_a_budget_of_zero_or_less_has_the_short_label_zero() -> None:
    assert format_flop_budget_short(0.0) == "0"
    assert format_flop_budget_short(-1.0) == "0"
