# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The macroscopic-field snapshot of a rollout, as ``visualize`` draws it.

A 1-D result is one line panel for each field, with the solver and the analytic
reference where there is one. A 2-D result is one heatmap for each field and vector
component, with the boundary layers tinted over each.

The inputs are *snapshot dicts* in display order (see
:func:`neurde.viz.rollout.snapshot.build_snapshot_dict`). They hold ``x`` (and ``y``)
cell centres, ``t``, ``group`` and one tensor for each field, ``(nx,)`` or ``(ny, nx)``
with ``y`` first. :class:`~neurde.config.components.plots.PlotRolloutStaticConfig` sets
how a figure is laid out and scaled.

``neurde.viz.rollout.snapshot`` builds the snapshot dicts and imports these builders.
They take plain dicts and tensors and return specs, so they stay apart from it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from neurde.config.components.plots import PlotRolloutStaticConfig, YScale
from neurde.fields.constants import VECTOR_OBSERVABLES
from neurde.viz.figures.build.heatmap import (
    BoundaryLayers,
    overlay_legend,
    prepare_boundary_overlays,
)
from neurde.viz.figures.layout import sized_figure
from neurde.viz.figures.scale import (
    auto_y_scale,
    is_positive,
    is_signed,
    padded_limits,
    scale_for,
    symlog_threshold,
)
from neurde.viz.figures.spec import (
    REFERENCE,
    SOLVER,
    FigureSpec,
    HeatmapPanel,
    LinePanel,
    Panel,
)
from neurde.viz.rollout.fields import (
    FieldPanel,
    apply_derivative,
    expand_field_panels,
    field_axis_label,
    field_panel_title,
    present_observable_fields,
    snapshot_panel_data,
    time_axis_label,
    to_numpy,
)

Tensor = torch.Tensor

# Side of the square whose area a line panel of a snapshot has.
LINE_PANEL_IN = 3.4


def _edges(centres: np.ndarray) -> np.ndarray:
    """Cell edges of uniformly spaced cell ``centres`` (unit spacing for one cell)."""
    step = float(centres[1] - centres[0]) if centres.size > 1 else 1.0
    return float(centres[0]) - 0.5 * step + step * np.arange(centres.size + 1)


# --- 1-D: lines ---------------------------------------------------------------------


def _line_scale(
    key: str, requested: YScale | None, values: np.ndarray
) -> tuple[YScale, float]:
    """
    The y scale of field ``key`` and its symlog threshold.

    ``requested`` is the configured scale. Without one, a positive field that spans many
    decades is symlog (:func:`~neurde.viz.figures.scale.auto_y_scale`) and any other is
    linear. A log axis cannot show a value that is not positive. It becomes symlog.

    Returns:
        The scale and the symlog threshold. The threshold is 1 unless the scale is
        symlog.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "linear", 1.0
    if requested is None:
        requested = auto_y_scale(finite) if is_positive(key) else "linear"
    if requested == "log" and np.any(finite <= 0.0):
        requested = "symlog"
    return requested, symlog_threshold(finite) if requested == "symlog" else 1.0


def _line_title(result: Mapping[str, Any]) -> str:
    return f"{result.get('group', '1d_case')}  |  {SOLVER.label}"


def _line_subtitle(result: Mapping[str, Any]) -> str:
    items = []
    if (nx := result.get("nx")) is not None:
        items.append(f"nx={int(nx)}")
    if (t := result.get("t")) is not None:
        items.append(f"{time_axis_label(result)}={float(t):.6f}")
    return " | ".join(items)


def line_snapshot_figure(
    result: Mapping[str, Any],
    static: PlotRolloutStaticConfig,
    *,
    reference: Mapping[str, Tensor] | None = None,
) -> FigureSpec:
    """
    Build one line panel for each observable of a 1-D result.

    The ``reference``, sampled on the same ``x``, is drawn behind the solver line where
    it has the field. ``static.layout`` is ``"panels"`` or ``"row"``. With ``"panels"``
    and four fields the grid is 2 x 2. Otherwise the panels form a row.
    ``static.y_scales`` sets the y scale of each field.

    Args:
        result: Snapshot dict of a 1-D rollout, with ``x``, ``t``, ``group`` and one
            tensor for each field.
        static: Static plot options of the rollout.
        reference: Reference tensors by field name, sampled on the ``x`` of ``result``.
            ``None`` draws none.

    Returns:
        The figure spec.

    Raises:
        ValueError: If ``result`` has no observable.
    """
    fields = present_observable_fields(result)
    if not fields:
        raise ValueError("No observables found in 1D result dict")
    x = to_numpy(result["x"]).astype(np.float64)
    panels: list[Panel] = []
    has_reference = False
    for key in fields:
        series = []
        if reference is not None and key in reference:
            has_reference = True
            series.append(REFERENCE.series(to_numpy(reference[key]).astype(np.float64)))
        series.append(SOLVER.series(to_numpy(result[key]).astype(np.float64)))
        drawn = [s.values for s in series]
        y_scale, linthresh = _line_scale(
            key, static.y_scales.get(key), np.concatenate(drawn)
        )
        panels.append(
            LinePanel(
                title=field_panel_title(key),
                x=x,
                series=tuple(series),
                y_lim=padded_limits(
                    drawn, symmetric=False, y_scale=y_scale, linthresh=linthresh
                ),
                y_scale=y_scale,
                y_linthresh=linthresh,
                xlabel="x",
                ylabel=field_axis_label(key),
            )
        )
    legend = [SOLVER.legend_entry()]
    if has_reference:
        legend.insert(0, REFERENCE.legend_entry())
    if static.layout == "panels" and len(panels) == 4:
        grid = (tuple(panels[:2]), tuple(panels[2:]))
    else:
        grid = (tuple(panels),)
    return sized_figure(
        grid,
        panel_in=LINE_PANEL_IN,
        title=_line_title(result),
        subtitle=_line_subtitle(result),
        legend=tuple(legend),
        shared_axes=False,
    )


# --- 2-D: heatmaps ------------------------------------------------------------------


def _field_data(result: Mapping[str, Any], panel: FieldPanel) -> np.ndarray:
    """The ``(ny, nx)`` array that ``panel`` shows, derived from its slab if needed."""
    try:
        recorded = snapshot_panel_data(result, panel)
    except KeyError as exc:
        raise KeyError(
            f"Unknown 2D field {panel.field!r}; available: {sorted(result.keys())}"
        ) from exc
    return apply_derivative(
        to_numpy(recorded).astype(np.float64),
        panel,
        (to_numpy(result["y"]), to_numpy(result["x"])),
    )


def field_snapshot_figure(
    result: Mapping[str, Any],
    static: PlotRolloutStaticConfig,
    *,
    fields: Sequence[str | FieldPanel] | None = None,
    overlays: BoundaryLayers | None = None,
) -> FigureSpec:
    """
    Build a heatmap for each field of a 2-D result and each vector component.

    The heatmaps are two to a row. Each has its own colourbar. The meaning of the field
    sets the colours (:data:`~neurde.viz.figures.scale.FIELD_MEANING`). A signed field,
    such as velocity, uses the diverging map spanning ``±`` its largest magnitude. Any
    other field uses the sequential map between its own minimum and maximum. A field
    that the table does not name is signed when its values run decisively to both sides
    of zero.

    ``static.symmetric`` makes every panel signed. ``static.xlim`` and ``static.ylim``
    zoom every panel. ``static.aspect`` sets ``"equal"`` or ``"auto"`` cells. The layers
    of ``overlays`` are tinted over each panel and listed once in the legend. An unknown
    field raises ``KeyError``.

    Args:
        result: Snapshot dict of a 2-D rollout, with ``x``, ``y``, ``t``, ``group`` and
            one array for each field.
        static: Static plot options of the rollout.
        fields: Fields to draw, as names or panels. ``None`` draws every observable of
            ``result``.
        overlays: Recording or boundary layers to tint over each panel, or ``None`` for
            none.

    Returns:
        The figure spec.

    Raises:
        ValueError: If there is no field to draw.
    """
    if fields is None:
        fields = present_observable_fields(result)
    vector_dim = 2
    for name in VECTOR_OBSERVABLES:
        data = result.get(name)
        if data is not None and data.ndim >= 3:
            vector_dim = int(data.shape[0])
            break
    expanded = expand_field_panels(fields, dimension=vector_dim)
    if not expanded:
        raise ValueError("No fields to draw in the 2D result dict")
    x_edges = _edges(to_numpy(result["x"]))
    y_edges = _edges(to_numpy(result["y"]))
    layers = tuple(
        prepare_boundary_overlays(overlays, shape=(y_edges.size - 1, x_edges.size - 1))
    )

    heatmaps: list[Panel | None] = []
    for panel in expanded:
        values = _field_data(result, panel)
        scale = scale_for(
            True if static.symmetric else is_signed(panel.field, panel.derivative),
            [values],
        )
        label = field_panel_title(panel)
        heatmaps.append(
            HeatmapPanel(
                title=label,
                values=values,
                x_edges=x_edges,
                y_edges=y_edges,
                scale=scale,
                colorbar_label=label,
                xlabel="x",
                ylabel="y",
                overlays=layers,
                x_lim=static.xlim,
                y_lim=static.ylim,
                aspect=static.aspect,
            )
        )
    ncols = min(2, len(heatmaps))
    nrows = math.ceil(len(heatmaps) / ncols)
    heatmaps.extend([None] * (nrows * ncols - len(heatmaps)))
    return sized_figure(
        tuple(tuple(heatmaps[r * ncols : (r + 1) * ncols]) for r in range(nrows)),
        title=(
            f"{result.get('group', '2D case')}  "
            f"{time_axis_label(result)} = {float(result['t']):.4f}"
        ),
        legend=overlay_legend(layers),
    )
