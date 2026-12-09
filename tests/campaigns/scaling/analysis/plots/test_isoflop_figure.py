# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.plots.isoflop_figure`: the figure subtitle."""

from __future__ import annotations

import math

import numpy as np
import pytest
from neurde.campaigns.scaling.analysis.approach2_fit import (
    fit_approach2_from_rows,
    fit_parabola_per_curve,
)
from neurde.campaigns.scaling.analysis.plots.isoflop_figure import (
    approach2_parabola_y,
    approach2_vertex_x,
    dense_isoflop_x_values,
    isoflop_subtitle,
)
from neurde.campaigns.scaling.analysis.plots.prepared import (
    prepare_scaling_plot,
)
from tests.support.campaigns import sample_rows, width_parabola_curve


def test_isoflop_subtitle_when_all_monotone():
    rows = sample_rows("power_law")
    approach2 = fit_approach2_from_rows(rows)
    prepared = prepare_scaling_plot(rows, approach2=approach2)
    subtitle = isoflop_subtitle(prepared)
    assert subtitle is not None
    assert "No interior IsoFLOP optimum" in subtitle
    assert "parameter grid" in subtitle


def _width_axis_fit_and_curve():
    curve = width_parabola_curve()
    fit = fit_parabola_per_curve(curve, x_axis="log10_width")
    assert fit is not None
    return fit, curve


@pytest.mark.parametrize("axis", ["parameters", "width"])
def test_the_parabola_of_a_width_fit_has_its_minimum_at_the_vertex_on_either_axis(axis):
    fit, curve = _width_axis_fit_and_curve()
    x_dense = dense_isoflop_x_values(curve, axis)
    y = approach2_parabola_y(fit, curve, x_dense, axis)
    vertex_x = approach2_vertex_x(fit, axis)
    assert vertex_x is not None
    assert math.isclose(x_dense[int(np.nanargmin(y))], vertex_x, rel_tol=0.1)


def test_the_vertex_of_a_fit_is_a_width_on_the_width_axis_and_a_count_on_the_other():
    fit, _ = _width_axis_fit_and_curve()
    assert approach2_vertex_x(fit, "width") == fit.vertex_width
    assert approach2_vertex_x(fit, "parameters") == fit.vertex_n_parameters
