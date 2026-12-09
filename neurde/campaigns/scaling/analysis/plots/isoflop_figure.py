# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the isoflop figure values that the Matplotlib and Plotly backends share.

The helpers give the axis values, the labels, the title and the VPNLS and parabola
overlays of the isoflop figure. They use numpy and no drawing library.

This is a separate file so that both backends compute the same values and neither
imports the other. The Plotly backend stays optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from neurde.campaigns.scaling.analysis.plots.prepared import (
    IsoflopCurve,
    ScalingPlotPrepared,
    format_flop_budget_short,
    vpnls_predictions_for_points,
)
from neurde.campaigns.scaling.analysis.vpnls_fit import VpnlsFitResult

IsoflopXAxis = Literal["parameters", "width"]
# The colour of a parabola that fails QC.
APPROACH2_FAIL_COLOR = "#9e9e9e"
# The lowest loss that a parabola keeps on a logarithmic axis.
LOSS_FLOOR = 1e-12


class _Approach2FitLike(Protocol):
    @property
    def x_axis(self) -> str: ...
    @property
    def vertex_n_parameters(self) -> float: ...
    @property
    def vertex_width(self) -> float | None: ...
    def eval_loss(self, x_values: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class IsoflopPlotConfig:
    """
    The options of the isoflop figure.

    Args:
        x_axis: The quantity on the x axis: ``parameters`` or ``width``.
        show_vpnls: If true, draw the VPNLS fit.
        show_approach2: If true, draw the Approach 2 parabolas.
        annotate_width: If true, label the parameter axis with the widths.
    """

    x_axis: IsoflopXAxis = "parameters"
    show_vpnls: bool = True
    show_approach2: bool = True
    annotate_width: bool = True


def format_n_parameters_short(n: float) -> str:
    """
    Format a parameter count with a unit suffix.

    Args:
        n: The parameter count.

    Returns:
        The count in millions (``M``) from 1e6, in thousands (``k``) from 1e3, and as an
        integer below that. The number is rounded to a whole number.
    """
    n = float(n)
    if n >= 1e6:
        return f"{round(n / 1e6)}M"
    if n >= 1e3:
        return f"{round(n / 1e3)}k"
    return f"{int(round(n))}"


def parameter_width_tick_labels(
    prepared: ScalingPlotPrepared,
) -> tuple[list[float], list[str]]:
    """
    Label each parameter count of the figure with its width.

    When two points share a parameter count, the width of the last one wins.

    Args:
        prepared: The prepared figure data.

    Returns:
        The parameter counts in increasing order, and for each a label of the form
        ``w<width>`` over ``(<short count>)``.
    """
    by_n: dict[int, int] = {}
    for curve in prepared.isoflop_curves:
        for point in curve.points:
            by_n[point.n_parameters] = point.width
    positions = [float(n) for n in sorted(by_n)]
    labels = [f"w{by_n[int(n)]}\n({format_n_parameters_short(n)})" for n in positions]
    return positions, labels


def isoflop_x_label(x_axis: IsoflopXAxis) -> str:
    """
    Name the x axis of the isoflop figure.

    Args:
        x_axis: The quantity on the x axis.

    Returns:
        ``Width`` or ``Parameters``.
    """
    return "Width" if x_axis == "width" else "Parameters"


def isoflop_x_values(curve: IsoflopCurve, x_axis: IsoflopXAxis) -> np.ndarray:
    """
    Give the x values of the points of a curve.

    Args:
        curve: The isoflop curve.
        x_axis: The quantity on the x axis.

    Returns:
        The width or the parameter count of each point.
    """
    if x_axis == "width":
        return np.array([p.width for p in curve.points], dtype=np.float64)
    return np.array([p.n_parameters for p in curve.points], dtype=np.float64)


def dense_isoflop_x_values(
    curve: IsoflopCurve, x_axis: IsoflopXAxis, *, num: int = 64
) -> np.ndarray:
    """
    Give a dense grid of x values over the range of a curve.

    The grid is linear for the width axis and geometric for the parameter axis.

    Args:
        curve: The isoflop curve.
        x_axis: The quantity on the x axis.
        num: The number of values.

    Returns:
        The grid, from the smallest to the largest x value of the curve.
    """
    x = isoflop_x_values(curve, x_axis)
    if x_axis == "width":
        return np.linspace(float(np.min(x)), float(np.max(x)), num=num)
    return np.geomspace(float(np.min(x)), float(np.max(x)), num=num)


def n_parameters_at_widths(curve: IsoflopCurve, widths: np.ndarray) -> np.ndarray:
    """
    Interpolate the parameter count of a curve at widths.

    Args:
        curve: The isoflop curve.
        widths: The widths. A width outside the curve takes the count of the nearest
            end.

    Returns:
        The parameter count at each width.
    """
    w_pts = np.array([p.width for p in curve.points], dtype=np.float64)
    n_pts = np.array([p.n_parameters for p in curve.points], dtype=np.float64)
    order = np.argsort(w_pts)
    return np.interp(widths, w_pts[order], n_pts[order])


def clip_parabola_for_log(
    parabola: np.ndarray,
    observed_losses: np.ndarray,
    *,
    floor: float = LOSS_FLOOR,
) -> np.ndarray:
    """
    Clip a parabola so that it draws on a logarithmic loss axis.

    The function turns a value that is zero or below into NaN. It keeps the other values
    between ``floor`` and five times the largest observed loss. It then turns a value
    below five percent of the smallest observed loss into NaN.

    Args:
        parabola: The parabola values.
        observed_losses: The losses of the points of the curve.
        floor: The lowest value that the function keeps.

    Returns:
        The clipped copy.
    """
    y = np.asarray(parabola, dtype=np.float64).copy()
    y_min = float(np.min(observed_losses))
    y_max = float(np.max(observed_losses))
    y[y <= 0] = np.nan
    y = np.clip(y, floor, y_max * 5.0)
    y[y < y_min * 0.05] = np.nan
    return y


def widths_at_n_parameters(curve: IsoflopCurve, n_parameters: np.ndarray) -> np.ndarray:
    """
    Interpolate the width of a curve at parameter counts.

    Args:
        curve: The isoflop curve.
        n_parameters: The parameter counts. A count outside the curve takes the width of
            the nearest end.

    Returns:
        The width at each count.
    """
    w_pts = np.array([p.width for p in curve.points], dtype=np.float64)
    n_pts = np.array([p.n_parameters for p in curve.points], dtype=np.float64)
    order = np.argsort(n_pts)
    return np.interp(n_parameters, n_pts[order], w_pts[order])


def approach2_parabola_y(
    fit: _Approach2FitLike,
    curve: IsoflopCurve,
    x_dense: np.ndarray,
    x_axis: IsoflopXAxis,
) -> np.ndarray:
    """
    Evaluate the Approach 2 parabola of a curve on a grid, clipped for a log axis.

    The parabola takes the logarithm of the quantity of the fit axis. The function maps
    the grid to that quantity along the curve when the figure axis is the other one.

    Args:
        fit: The fit, with its axis and its parabola.
        curve: The isoflop curve.
        x_dense: The grid of x values.
        x_axis: The quantity on the x axis.

    Returns:
        The loss on the grid.
    """
    if x_axis == "width":
        widths = x_dense
        n_parameters = n_parameters_at_widths(curve, x_dense)
    else:
        n_parameters = x_dense
        widths = widths_at_n_parameters(curve, x_dense)
    fit_quantity = widths if fit.x_axis == "log10_width" else n_parameters
    raw = fit.eval_loss(np.log10(np.maximum(fit_quantity, 1.0)))
    losses = np.array([p.loss for p in curve.points], dtype=np.float64)
    return clip_parabola_for_log(raw, losses)


def approach2_vertex_x(fit: _Approach2FitLike, x_axis: IsoflopXAxis) -> float | None:
    """
    Give the x position of the vertex of a parabola on the figure axis.

    Args:
        fit: The fit.
        x_axis: The quantity on the x axis.

    Returns:
        The width at the vertex on the width axis, ``None`` when the fit has no width.
        The parameter count at the vertex on the parameter axis.
    """
    return fit.vertex_width if x_axis == "width" else fit.vertex_n_parameters


def isoflop_subtitle(prepared: ScalingPlotPrepared) -> str | None:
    """
    Summarize the Approach 2 QC result of the figure.

    Args:
        prepared: The prepared figure data.

    Returns:
        ``None`` when there are no fits or every fit passes. A note about the missing
        interior optimum when no fit passes and every fit is flagged monotone. Otherwise
        the count of budgets that passed.
    """
    if prepared.approach2 is None or not prepared.approach2.curves:
        return None
    curves = prepared.approach2.curves
    n_pass = sum(1 for c in curves if c.qc.qc_pass)
    if n_pass == len(curves):
        return None
    if n_pass == 0 and all(
        "monotone_in_loss_vs_params" in c.qc.qc_flags for c in curves
    ):
        return "No interior IsoFLOP optimum in sampled parameter grid"
    return f"Approach 2 QC: {n_pass}/{len(curves)} budgets passed"


def isoflop_title(prepared: ScalingPlotPrepared) -> str:
    """
    Build the title of the isoflop figure.

    Args:
        prepared: The prepared figure data.

    Returns:
        The title, with the QC subtitle on a second line when there is one.
    """
    title = "Isoflop scaling curves"
    subtitle = isoflop_subtitle(prepared)
    if subtitle:
        return f"{title}\n{subtitle}"
    return title


def budget_legend_label(curve: IsoflopCurve) -> str:
    """
    Build the legend label of a budget.

    Args:
        curve: The isoflop curve.

    Returns:
        The short budget followed by ``FLOPs``.
    """
    return format_flop_budget_short(curve.flop_budget) + " FLOPs"


def vpnls_overlay_y(
    fit: VpnlsFitResult,
    curve: IsoflopCurve,
) -> np.ndarray:
    """
    Evaluate the VPNLS fit at the points of a curve.

    Args:
        fit: The fitted surface.
        curve: The isoflop curve.

    Returns:
        The predicted loss at each point.
    """
    return vpnls_predictions_for_points(fit, curve.points)
