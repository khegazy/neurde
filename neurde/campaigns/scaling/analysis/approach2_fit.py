# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fit a parabola to each isoflop curve of a scaling campaign (Approach 2).

Each budget gets a least-squares parabola of the loss against the base-10 logarithm of
the parameter count, or of the width. The vertex of the parabola is the optimal capacity
for that budget, and a QC record rates each fit.

This is a separate file from ``vpnls_fit.py`` because it is a different method. It needs
only numpy, while the VPNLS fit needs the ``vpnls`` package.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from neurde.campaigns.scaling.analysis.plots.prepared import (
    LOSS_COLUMNS,
    IsoflopCurve,
    IsoflopPoint,
)
from neurde.campaigns.scaling.analysis.qc import (
    DEFAULT_EDGE_MARGIN_FRAC,
    DEFAULT_MIN_R_SQUARED,
    IsoflopCurveQc,
    evaluate_isoflop_curve_qc,
)

XAxis = Literal["log10_n_parameters", "log10_width"]


@dataclass(frozen=True)
class Approach2CurveFit:
    """
    The parabola fitted to one isoflop curve, with its vertex and its QC record.

    The loss follows ``a * x**2 + b * x + c``, with ``x`` the base-10 logarithm of the
    parameter count or of the width.

    Args:
        budget_label: The short label of the FLOP budget.
        flop_budget: The FLOP budget of the curve.
        n_points: The number of points that the fit used.
        x_axis: The quantity whose logarithm is ``x``.
        a: The quadratic coefficient. It is 0 for a fit on two points.
        b: The linear coefficient.
        c: The constant term.
        r_squared: The coefficient of determination of the fit.
        vertex_n_parameters: The parameter count at the vertex. On the
            ``log10_n_parameters`` axis it is the minimum of the parabola. On the
            ``log10_width`` axis it is interpolated along the curve in the logarithm of
            the width. When the parabola does not open upward it is the parameter count
            of the point of lowest loss.
        vertex_width: The width at the vertex. On the ``log10_width`` axis it is the
            minimum of the parabola. On the other axis it is interpolated along the
            curve in the logarithm of the parameter count. ``None`` for a curve with no
            points.
        vertex_loss: The loss at the vertex, or the lowest observed loss when the
            parabola does not open upward.
        qc: The QC record of the fit.
    """

    budget_label: str
    flop_budget: float
    n_points: int
    x_axis: XAxis
    a: float
    b: float
    c: float
    r_squared: float
    vertex_n_parameters: float
    vertex_width: float | None
    vertex_loss: float
    qc: IsoflopCurveQc

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the fit to a plain dictionary, with the QC record as a dictionary too.

        Returns:
            The dictionary.
        """
        payload = asdict(self)
        payload["qc"] = self.qc.to_dict()
        return payload

    def eval_loss(self, x_values: np.ndarray) -> np.ndarray:
        """
        Evaluate the parabola.

        Args:
            x_values: The values of ``x``, the base-10 logarithm of the fit axis.

        Returns:
            The loss at each value.
        """
        x = np.asarray(x_values, dtype=np.float64)
        return self.a * x**2 + self.b * x + self.c


@dataclass(frozen=True)
class Approach2FitResult:
    """
    The parabola fits of every isoflop curve of a campaign.

    Args:
        x_axis: The quantity whose logarithm is ``x``.
        loss_key: The loss that was fitted, ``valid`` or ``train``.
        curves: One fit for each budget.
    """

    x_axis: XAxis
    loss_key: str
    curves: tuple[Approach2CurveFit, ...]

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result to a plain dictionary.

        Returns:
            The dictionary, with each curve converted by ``Approach2CurveFit.to_dict``.
        """
        return {
            "x_axis": self.x_axis,
            "loss_key": self.loss_key,
            "curves": [curve.to_dict() for curve in self.curves],
        }

    def by_budget(self) -> dict[str, Approach2CurveFit]:
        """
        Index the fits by budget label.

        Returns:
            The fits, keyed by ``budget_label``.
        """
        return {curve.budget_label: curve for curve in self.curves}


def load_approach2_fit(path: str | Path) -> Approach2FitResult:
    """
    Read the result of an Approach 2 fit from a JSON file.

    A missing ``x_axis`` is ``log10_n_parameters`` and a missing ``loss_key`` is
    ``valid``.

    Args:
        path: The JSON file. A leading ``~`` expands to the home directory.

    Returns:
        The result.
    """
    data = json.loads(Path(path).expanduser().read_text())
    curves: list[Approach2CurveFit] = []
    for item in data.get("curves", []):
        qc_raw = dict(item["qc"])
        qc_raw["qc_flags"] = tuple(qc_raw.get("qc_flags", ()))
        qc = IsoflopCurveQc(**qc_raw)
        curves.append(
            Approach2CurveFit(
                budget_label=str(item["budget_label"]),
                flop_budget=float(item["flop_budget"]),
                n_points=int(item["n_points"]),
                x_axis=item.get("x_axis", data.get("x_axis", "log10_n_parameters")),
                a=float(item["a"]),
                b=float(item["b"]),
                c=float(item["c"]),
                r_squared=float(item["r_squared"]),
                vertex_n_parameters=float(item["vertex_n_parameters"]),
                vertex_width=(
                    float(item["vertex_width"])
                    if item.get("vertex_width") is not None
                    else None
                ),
                vertex_loss=float(item["vertex_loss"]),
                qc=qc,
            )
        )
    return Approach2FitResult(
        x_axis=data.get("x_axis", "log10_n_parameters"),
        loss_key=str(data.get("loss_key", "valid")),
        curves=tuple(curves),
    )


def _r_squared(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Return the coefficient of determination of a fit."""
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0:
        return 1.0 if ss_res <= 0 else 0.0
    return 1.0 - ss_res / ss_tot


def _vertex_width(points: tuple[IsoflopPoint, ...], vertex_n: float) -> float | None:
    """Interpolate the width at the vertex parameter count along a curve."""
    if not points:
        return None
    n_vals = np.array([p.n_parameters for p in points], dtype=np.float64)
    widths = np.array([p.width for p in points], dtype=np.float64)
    order = np.argsort(n_vals)
    n_sorted = n_vals[order]
    w_sorted = widths[order]
    log_n = np.log10(np.maximum(n_sorted, 1.0))
    target = np.log10(max(vertex_n, 1.0))
    if target <= log_n[0]:
        return float(w_sorted[0])
    if target >= log_n[-1]:
        return float(w_sorted[-1])
    return float(np.interp(target, log_n, w_sorted))


def _vertex_n_parameters(
    points: tuple[IsoflopPoint, ...], vertex_width: float
) -> float:
    """Interpolate the parameter count at the vertex width along a curve."""
    widths = np.array([p.width for p in points], dtype=np.float64)
    n_vals = np.array([p.n_parameters for p in points], dtype=np.float64)
    order = np.argsort(widths)
    log_w = np.log10(widths[order])
    log_n = np.log10(np.maximum(n_vals[order], 1.0))
    target = np.log10(vertex_width)
    return float(10 ** np.interp(target, log_w, log_n))


def fit_parabola_per_curve(
    curve: IsoflopCurve,
    *,
    x_axis: XAxis = "log10_n_parameters",
    flop_rel_err_band: float = 0.05,
    min_r_squared: float = DEFAULT_MIN_R_SQUARED,
    edge_margin_frac: float = DEFAULT_EDGE_MARGIN_FRAC,
) -> Approach2CurveFit | None:
    """
    Fit a parabola to one isoflop curve.

    A curve of three or more points gets a quadratic fit. A curve of two points gets a
    line, with ``a`` set to 0, and the QC record flags it. A curve of fewer than two
    points has no fit. The vertex is ``-b / (2 * a)`` when ``a`` is positive. Otherwise
    it is the point of lowest loss.

    Args:
        curve: The isoflop curve.
        x_axis: The quantity whose logarithm is ``x``.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|`` of a
            point.
        min_r_squared: The ``r_squared`` below which the QC record flags the fit.
        edge_margin_frac: The margin that the QC record allows between the vertex and
            the sampled range, as a fraction of that range.

    Returns:
        The fit, or ``None`` if the curve has fewer than two points.
    """
    if len(curve.points) < 2:
        return None

    n_parameters = np.array([p.n_parameters for p in curve.points], dtype=np.float64)
    losses = np.array([p.loss for p in curve.points], dtype=np.float64)
    rel_errors = np.array(
        [
            p.flop_rel_error if p.flop_rel_error is not None else 0.0
            for p in curve.points
        ],
        dtype=np.float64,
    )

    if x_axis == "log10_width":
        x = np.log10(np.array([p.width for p in curve.points], dtype=np.float64))
    else:
        x = np.log10(np.maximum(n_parameters, 1.0))

    if len(curve.points) >= 3:
        a, b, c = np.polyfit(x, losses, deg=2)
        y_hat = a * x**2 + b * x + c
        r2 = _r_squared(losses, y_hat)
    else:
        # Two points: degenerate parabola (linear); mark weak QC downstream.
        b_lin, c_lin = np.polyfit(x, losses, deg=1)
        a, b, c = 0.0, float(b_lin), float(c_lin)
        y_hat = b * x + c
        r2 = _r_squared(losses, y_hat)

    qc = evaluate_isoflop_curve_qc(
        budget_label=curve.budget_label,
        flop_budget=curve.flop_budget,
        n_parameters=n_parameters,
        losses=losses,
        flop_rel_errors=rel_errors,
        a=float(a),
        b=float(b),
        c=float(c),
        r_squared=float(r2),
        flop_rel_err_band=flop_rel_err_band,
        min_r_squared=min_r_squared,
        edge_margin_frac=edge_margin_frac,
        x_values=x,
    )

    vertex_width: float | None
    if a > 0:
        vertex_log10_x = float(-b / (2.0 * a))
        vertex_loss = float(a * vertex_log10_x**2 + b * vertex_log10_x + c)
        if x_axis == "log10_width":
            vertex_width = float(10**vertex_log10_x)
            vertex_n = _vertex_n_parameters(curve.points, vertex_width)
        else:
            vertex_n = float(10**vertex_log10_x)
            vertex_width = _vertex_width(curve.points, vertex_n)
    else:
        best_idx = int(np.argmin(losses))
        vertex_n = float(n_parameters[best_idx])
        vertex_loss = float(losses[best_idx])
        vertex_width = _vertex_width(curve.points, vertex_n)

    return Approach2CurveFit(
        budget_label=curve.budget_label,
        flop_budget=curve.flop_budget,
        n_points=len(curve.points),
        x_axis=x_axis,
        a=float(a),
        b=float(b),
        c=float(c),
        r_squared=float(r2),
        vertex_n_parameters=vertex_n,
        vertex_width=vertex_width,
        vertex_loss=vertex_loss,
        qc=qc,
    )


def fit_approach2_from_rows(
    rows: list[dict[str, Any]],
    *,
    loss_key: str = "valid",
    x_axis: XAxis = "log10_n_parameters",
    flop_rel_err_band: float = 0.05,
    min_r_squared: float = DEFAULT_MIN_R_SQUARED,
    edge_margin_frac: float = DEFAULT_EDGE_MARGIN_FRAC,
) -> Approach2FitResult:
    """
    Fit a parabola to every isoflop curve of the export rows.

    The rows group by budget through ``prepare_scaling_plot``, which raises
    ``ValueError`` when no row is usable.

    Args:
        rows: The rows of the export CSV, one dictionary for each cooldown.
        loss_key: The loss to fit: ``valid``, ``train`` or the name of a column.
        x_axis: The quantity whose logarithm is ``x``.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|`` of a
            point.
        min_r_squared: The ``r_squared`` below which the QC record flags a fit.
        edge_margin_frac: The margin that the QC record allows between the vertex and
            the sampled range, as a fraction of that range.

    Returns:
        The fits of the curves that have enough points.

    Raises:
        ValueError: If no curve has enough points.
    """
    from neurde.campaigns.scaling.analysis.plots.prepared import prepare_scaling_plot

    prepared = prepare_scaling_plot(
        rows,
        loss_key=loss_key,
        flop_rel_err_band=flop_rel_err_band,
    )
    fits: list[Approach2CurveFit] = []
    for curve in prepared.isoflop_curves:
        fit = fit_parabola_per_curve(
            curve,
            x_axis=x_axis,
            flop_rel_err_band=flop_rel_err_band,
            min_r_squared=min_r_squared,
            edge_margin_frac=edge_margin_frac,
        )
        if fit is not None:
            fits.append(fit)
    if not fits:
        raise ValueError("no isoflop curves with enough points for Approach 2 fits")
    return Approach2FitResult(
        x_axis=x_axis,
        loss_key=loss_key if loss_key in LOSS_COLUMNS else loss_key,
        curves=tuple(fits),
    )
