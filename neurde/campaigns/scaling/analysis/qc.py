# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Check the quality of an isoflop curve and of its parabola fit.

``evaluate_isoflop_curve_qc`` raises a flag for each failed check and returns them in an
``IsoflopCurveQc``. The checks cover the number of points, the FLOP accounting, the
shape of the loss and the parabola.

This is a separate file because ``approach2_fit.py`` and the fit script both import it.
The FLOP and shape checks also rate a curve that has no fit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from neurde.campaigns.scaling.analysis.report import DEFAULT_FLOP_REL_ERR_BAND

QcFlag = Literal[
    "insufficient_points",
    "non_positive_curvature",
    "weak_curvature",
    "optimum_below_grid",
    "optimum_above_grid",
    "poor_parabola_fit",
    "monotone_in_loss_vs_params",
    "flop_out_of_band",
]

# The fewest points that a parabola fit needs.
MIN_ISOLOP_POINTS = 3
# The R-squared below which a parabola fit is poor.
DEFAULT_MIN_R_SQUARED = 0.5
# The margin, as a fraction of the sampled range, that a vertex can lie outside it.
DEFAULT_EDGE_MARGIN_FRAC = 0.05
# The curvature, as a fraction of the loss span, below which a parabola is weak.
DEFAULT_WEAK_CURVATURE_REL = 1e-4


@dataclass(frozen=True)
class IsoflopCurveQc:
    """
    The QC result of one isoflop curve.

    Args:
        budget_label: The short label of the FLOP budget.
        flop_budget: The FLOP budget of the curve.
        qc_pass: True when no flag is raised.
        qc_flags: The raised flags.
        vertex_n_parameters: The parameter count at the vertex. ``None`` when the
            parabola has no interior minimum or is not a fit on the parameter count.
        vertex_loss: The loss at the vertex. ``None`` when the parabola has no interior
            minimum.
        notes: The reasons of the flags, joined with semicolons.
    """

    budget_label: str
    flop_budget: float
    qc_pass: bool
    qc_flags: tuple[str, ...]
    vertex_n_parameters: float | None = None
    vertex_loss: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the record to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)


def _loss_span(losses: np.ndarray) -> float:
    """Return the largest loss minus the smallest, or 0 for no losses."""
    if losses.size == 0:
        return 0.0
    return float(np.max(losses) - np.min(losses))


def evaluate_isoflop_curve_qc(
    *,
    budget_label: str,
    flop_budget: float,
    n_parameters: np.ndarray,
    losses: np.ndarray,
    flop_rel_errors: np.ndarray | None = None,
    a: float | None = None,
    b: float | None = None,
    r_squared: float | None = None,
    c: float | None = None,
    flop_rel_err_band: float = DEFAULT_FLOP_REL_ERR_BAND,
    min_r_squared: float = DEFAULT_MIN_R_SQUARED,
    edge_margin_frac: float = DEFAULT_EDGE_MARGIN_FRAC,
    x_values: np.ndarray | None = None,
) -> IsoflopCurveQc:
    """
    Check one isoflop curve and its parabola.

    The checks and their flags are:

    - ``insufficient_points``: fewer than ``MIN_ISOLOP_POINTS`` points.
    - ``monotone_in_loss_vs_params``: the loss never turns around along the parameter
      count.
    - ``flop_out_of_band``: a point with ``|F_actual / F_budget - 1|`` above the band.
    - ``non_positive_curvature``: ``a`` is not positive, so the parabola has no minimum.
    - ``weak_curvature``: ``a`` is below ``DEFAULT_WEAK_CURVATURE_REL`` of the loss
      span.
    - ``poor_parabola_fit``: ``r_squared`` is below ``min_r_squared``.
    - ``optimum_below_grid`` and ``optimum_above_grid``: the vertex lies outside the
      sampled range of the fit axis by more than the margin.

    The checks on the parabola need ``a``, ``b`` and at least ``MIN_ISOLOP_POINTS``
    points. The last four need a positive ``a``.

    Args:
        budget_label: The short label of the FLOP budget.
        flop_budget: The FLOP budget of the curve.
        n_parameters: The parameter count of each point.
        losses: The loss of each point, in the order of ``n_parameters``.
        flop_rel_errors: The ``F_actual / F_budget - 1`` of each point. ``None`` skips
            the FLOP check.
        a: The quadratic coefficient of the loss against ``x``, the base-10 logarithm of
            the parameter count or of the fit axis given in ``x_values``. ``None`` skips
            the checks on the parabola.
        b: The linear coefficient. ``None`` skips the checks on the parabola.
        r_squared: The coefficient of determination of the fit. ``None`` skips its
            check.
        c: The constant term. ``None`` counts as 0 in the loss at the vertex.
        flop_rel_err_band: The largest accepted ``|F_actual / F_budget - 1|``.
        min_r_squared: The ``r_squared`` below which the fit is poor.
        edge_margin_frac: The margin between the vertex and the sampled range, as a
            fraction of that range.
        x_values: The ``x`` of each point, when the fit axis is not the parameter count.
            ``None`` takes the base-10 logarithm of ``n_parameters``. The record then
            leaves the vertex parameter count unset.

    Returns:
        The QC record.
    """
    flags: list[str] = []
    notes: list[str] = []
    n_points = int(n_parameters.size)

    if n_points < MIN_ISOLOP_POINTS:
        flags.append("insufficient_points")
        notes.append(f"need >={MIN_ISOLOP_POINTS} points, got {n_points}")

    if n_points >= 2:
        order = np.argsort(n_parameters)
        sorted_loss = losses[order]
        if np.all(np.diff(sorted_loss) >= 0) or np.all(np.diff(sorted_loss) <= 0):
            flags.append("monotone_in_loss_vs_params")
            notes.append("loss is monotone in parameter count (no interior optimum)")

    if flop_rel_errors is not None and flop_rel_errors.size:
        if np.any(np.abs(flop_rel_errors) > float(flop_rel_err_band)):
            flags.append("flop_out_of_band")
            notes.append(f"|F_actual/F_budget - 1| exceeds {flop_rel_err_band:.1%}")

    vertex_log10: float | None = None
    vertex_n: float | None = None
    vertex_loss: float | None = None

    if a is not None and b is not None and n_points >= MIN_ISOLOP_POINTS:
        if a <= 0:
            flags.append("non_positive_curvature")
            notes.append("parabola does not open upward (no interior minimum)")
        else:
            span = _loss_span(losses)
            if span > 0 and abs(a) / span < DEFAULT_WEAK_CURVATURE_REL:
                flags.append("weak_curvature")
                notes.append("parabola curvature is small relative to loss span")

            x = (
                np.log10(np.maximum(n_parameters.astype(np.float64), 1.0))
                if x_values is None
                else x_values
            )
            x_min, x_max = float(np.min(x)), float(np.max(x))
            x_span = max(x_max - x_min, 1e-12)
            margin = edge_margin_frac * x_span
            vertex_log10 = float(-b / (2.0 * a))
            vertex_n = float(10**vertex_log10) if x_values is None else None
            intercept = float(c) if c is not None else 0.0
            vertex_loss = float(a * vertex_log10**2 + b * vertex_log10 + intercept)
            if r_squared is not None and r_squared < min_r_squared:
                flags.append("poor_parabola_fit")
                notes.append(f"R²={r_squared:.3f} < {min_r_squared:.3f}")
            if vertex_log10 < x_min - margin:
                flags.append("optimum_below_grid")
                notes.append("parabola vertex below sampled range")
            elif vertex_log10 > x_max + margin:
                flags.append("optimum_above_grid")
                notes.append("parabola vertex above sampled range")

    qc_pass = not flags
    return IsoflopCurveQc(
        budget_label=budget_label,
        flop_budget=float(flop_budget),
        qc_pass=qc_pass,
        qc_flags=tuple(flags),
        vertex_n_parameters=vertex_n,
        vertex_loss=vertex_loss,
        notes="; ".join(notes),
    )
