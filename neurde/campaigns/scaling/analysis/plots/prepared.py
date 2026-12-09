# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the prepared data of a scaling-law figure and the step that builds it from a CSV.

The Matplotlib and Plotly backends and ``isoflop_figure.py`` all draw from these
records. They live in one file so that the two backends draw the same data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from neurde.campaigns.scaling.analysis.report import DEFAULT_FLOP_REL_ERR_BAND
from neurde.campaigns.scaling.analysis.vpnls_fit import (
    VpnlsFitResult,
    eval_vpnls_surface,
    load_vpnls_fit,
)
from neurde.campaigns.scaling.step_planner import format_flop_budget_label
from neurde.utils.fs import PathLike, resolve_user_path

if TYPE_CHECKING:
    from neurde.campaigns.scaling.analysis.approach2_fit import Approach2FitResult

LOSS_COLUMNS = {
    "valid": "valid_loss",
    "train": "train_loss",
}


@dataclass(frozen=True)
class IsoflopPoint:
    """
    One cooldown at its end step: a point on an isoflop curve.

    Args:
        cooldown_id: The name of the cooldown.
        width: The primary analysis width of the point.
        budget_label: The short label of the FLOP budget.
        flop_budget: The target cumulative training FLOPs.
        n_parameters: The parameter count of the point.
        global_step: The global step of the metrics.
        loss: The loss of the figure, validation or training.
        cumulative_flops: The cumulative training FLOPs at ``global_step``.
        flop_rel_error: ``cumulative_flops / flop_budget - 1``. ``None`` when the export
            has none.
    """

    cooldown_id: str
    width: int
    budget_label: str
    flop_budget: float
    n_parameters: int
    global_step: int
    loss: float
    cumulative_flops: float
    flop_rel_error: float | None


@dataclass(frozen=True)
class IsoflopCurve:
    """
    The points of one FLOP budget.

    Args:
        budget_label: The short label of the budget.
        flop_budget: The budget in FLOPs.
        points: The points, sorted by parameter count.
    """

    budget_label: str
    flop_budget: float
    points: tuple[IsoflopPoint, ...]


@dataclass(frozen=True)
class WidthCurve:
    """
    The points of one width across the budgets.

    Args:
        width: The primary analysis width.
        points: The points, sorted by cumulative FLOPs.
    """

    width: int
    points: tuple[IsoflopPoint, ...]


@dataclass(frozen=True)
class QcRow:
    """
    The FLOP error of one cooldown.

    Args:
        cooldown_id: The name of the cooldown.
        budget_label: The short label of the budget.
        width: The primary analysis width.
        flop_rel_error: ``cumulative_flops / flop_budget - 1``.
    """

    cooldown_id: str
    budget_label: str
    width: int
    flop_rel_error: float


@dataclass(frozen=True)
class ScalingPlotPrepared:
    """
    The data that every scaling figure draws from.

    Args:
        isoflop_curves: The curves, sorted by budget.
        width_curves: The curves, sorted by width.
        qc_rows: The FLOP errors, sorted by budget label and width.
        fit: The VPNLS fit. ``None`` when there is none.
        approach2: The Approach 2 fits. ``None`` when there are none.
        loss_label: The name of the loss on the axes.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|``.
    """

    isoflop_curves: tuple[IsoflopCurve, ...]
    width_curves: tuple[WidthCurve, ...]
    qc_rows: tuple[QcRow, ...]
    fit: VpnlsFitResult | None
    approach2: Approach2FitResult | None
    loss_label: str
    flop_rel_err_band: float


def load_export_csv(path: PathLike) -> list[dict[str, Any]]:
    """
    Read the export CSV of a campaign.

    Args:
        path: The CSV file. A leading ``~`` expands to the home directory.

    Returns:
        One dictionary for each row. Every value is a string.
    """
    csv_path = resolve_user_path(path)
    with csv_path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_float(value: str | float | None) -> float | None:
    """Parse a float, or return None for an empty or invalid value."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: str | float | None) -> int | None:
    """Parse an integer through a float, or return None for no value."""
    parsed = _parse_float(value)
    if parsed is None:
        return None
    return int(parsed)


def _point_from_row(row: dict[str, Any], *, loss_column: str) -> IsoflopPoint | None:
    """Build a point from an ``ok`` row, or return None if a field is missing."""
    if row.get("status") != "ok":
        return None
    loss = _parse_float(row.get(loss_column))
    n_parameters = _parse_int(row.get("n_parameters_planned"))
    global_step = _parse_int(row.get("global_step"))
    cumulative_flops = _parse_float(row.get("cumulative_flops"))
    width = _parse_int(row.get("width"))
    flop_budget = _parse_float(row.get("flop_budget"))
    if (
        loss is None
        or n_parameters is None
        or global_step is None
        or cumulative_flops is None
        or width is None
        or flop_budget is None
    ):
        return None
    return IsoflopPoint(
        cooldown_id=str(row["cooldown_id"]),
        width=width,
        budget_label=str(row["budget_label"]),
        flop_budget=flop_budget,
        n_parameters=n_parameters,
        global_step=global_step,
        loss=loss,
        cumulative_flops=cumulative_flops,
        flop_rel_error=_parse_float(row.get("flop_rel_error")),
    )


def prepare_scaling_plot(
    rows: list[dict[str, Any]],
    *,
    fit: VpnlsFitResult | None = None,
    approach2: Approach2FitResult | None = None,
    loss_key: str = "valid",
    flop_rel_err_band: float = DEFAULT_FLOP_REL_ERR_BAND,
) -> ScalingPlotPrepared:
    """
    Filter the export rows and group them for the isoflop, width and QC figures.

    Only the rows with the status ``ok`` count. A row with no usable loss or compute
    metric gives no point.

    Args:
        rows: The rows of the export CSV, one dictionary for each cooldown.
        fit: The VPNLS fit to carry. ``None`` carries none.
        approach2: The Approach 2 fits to carry. ``None`` carries none.
        loss_key: The loss to plot: ``valid``, ``train`` or the name of a column.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|``.

    Returns:
        The prepared data.

    Raises:
        ValueError: If no ``ok`` row has a loss and the compute metrics.
    """
    loss_column = LOSS_COLUMNS.get(loss_key, loss_key)

    points: list[IsoflopPoint] = []
    qc_rows: list[QcRow] = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        rel_err = _parse_float(row.get("flop_rel_error"))
        if rel_err is not None:
            width = _parse_int(row.get("width"))
            if width is not None:
                qc_rows.append(
                    QcRow(
                        cooldown_id=str(row["cooldown_id"]),
                        budget_label=str(row.get("budget_label", "")),
                        width=width,
                        flop_rel_error=rel_err,
                    )
                )
        parsed = _point_from_row(row, loss_column=loss_column)
        if parsed is not None:
            points.append(parsed)

    if not points:
        raise ValueError("no ok cooldown rows with loss and compute metrics to plot")

    by_budget: dict[str, list[IsoflopPoint]] = {}
    for point in points:
        by_budget.setdefault(point.budget_label, []).append(point)

    isoflop_curves: list[IsoflopCurve] = []
    for budget_label in sorted(
        by_budget, key=lambda label: by_budget[label][0].flop_budget
    ):
        budget_points = sorted(by_budget[budget_label], key=lambda p: p.n_parameters)
        isoflop_curves.append(
            IsoflopCurve(
                budget_label=budget_label,
                flop_budget=budget_points[0].flop_budget,
                points=tuple(budget_points),
            )
        )

    by_width: dict[int, list[IsoflopPoint]] = {}
    for point in points:
        by_width.setdefault(point.width, []).append(point)

    width_curves: list[WidthCurve] = []
    for width in sorted(by_width):
        width_points = sorted(by_width[width], key=lambda p: p.cumulative_flops)
        width_curves.append(WidthCurve(width=width, points=tuple(width_points)))

    qc_rows_sorted = sorted(qc_rows, key=lambda row: (row.budget_label, row.width))
    return ScalingPlotPrepared(
        isoflop_curves=tuple(isoflop_curves),
        width_curves=tuple(width_curves),
        qc_rows=tuple(qc_rows_sorted),
        fit=fit,
        approach2=approach2,
        loss_label=loss_key if loss_key in LOSS_COLUMNS else loss_column,
        flop_rel_err_band=float(flop_rel_err_band),
    )


def prepare_scaling_plot_from_csv(
    csv_path: str | Path,
    *,
    vpnls_fit_path: str | Path | None = None,
    approach2_fit_path: str | Path | None = None,
    loss_key: str = "valid",
    flop_rel_err_band: float = DEFAULT_FLOP_REL_ERR_BAND,
) -> ScalingPlotPrepared:
    """
    Read an export CSV, and the optional fit files, and prepare the figure data.

    Args:
        csv_path: The export CSV file.
        vpnls_fit_path: The VPNLS fit JSON file. ``None`` reads none.
        approach2_fit_path: The Approach 2 fit JSON file. ``None`` reads none.
        loss_key: The loss to plot: ``valid``, ``train`` or the name of a column.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|``.

    Returns:
        The prepared data.
    """
    rows = load_export_csv(csv_path)
    fit = load_vpnls_fit(vpnls_fit_path) if vpnls_fit_path is not None else None
    approach2 = None
    if approach2_fit_path is not None:
        from neurde.campaigns.scaling.analysis.approach2_fit import load_approach2_fit

        approach2 = load_approach2_fit(approach2_fit_path)
    return prepare_scaling_plot(
        rows,
        fit=fit,
        approach2=approach2,
        loss_key=loss_key,
        flop_rel_err_band=flop_rel_err_band,
    )


def vpnls_predictions_for_points(
    fit: VpnlsFitResult,
    points: tuple[IsoflopPoint, ...] | list[IsoflopPoint],
) -> np.ndarray:
    """
    Evaluate a VPNLS fit at the points of a curve.

    Args:
        fit: The fitted surface.
        points: The points, with their parameter counts and global steps.

    Returns:
        The predicted loss at each point, in order.
    """
    n_params = np.array([p.n_parameters for p in points], dtype=np.float64)
    steps = np.array([p.global_step for p in points], dtype=np.float64)
    return eval_vpnls_surface(fit, n_params, steps)


def format_flop_budget_short(budget: float) -> str:
    """
    Format a budget as a short label.

    Args:
        budget: The budget in FLOPs.

    Returns:
        ``0`` for a budget of zero or less. Otherwise ``<mantissa>e<exponent>``, such as
        ``5e13`` or ``1.51e14``. The label is that of ``format_flop_budget_label``
        without its ``b``, so two different budgets never share it.
    """
    if budget <= 0:
        return "0"
    return format_flop_budget_label(budget).removeprefix("b")
