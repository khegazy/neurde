# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The comparison figure of a prediction and its target, from ``eval`` and training.

Inputs are physical ``(channels, nx[, ny])`` arrays. Two 2-D datasets give a grid of
``[prediction, target, difference]`` rows by channel. One 2-D dataset gives one heatmap
for each channel. 1-D data gives one line panel for each channel, with a line for each
dataset. A line-out of 2-D data does the same. Heatmaps put x horizontal and y up.

``evaluation.py``, ``training.py`` and ``eval_context.py`` import it. It takes plain
arrays and knows no model. The caller supplies the offsets and the meaning of the
quantity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from neurde.utils.tensor import dtype_tiny
from neurde.viz.figures.layout import sized_figure
from neurde.viz.figures.scale import padded_limits, resolve_signed, scale_for
from neurde.viz.figures.spec import (
    PREDICTION,
    TARGET,
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LinePanel,
    Panel,
    unit_edges,
)

# Side of the square whose area a panel of the pair figure has: three rows of them.
PAIR_PANEL_IN = 3.4


class ComparisonOptions(BaseModel):
    """
    How a comparison figure reads its data.

    A comment above each field says what it does.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # What the quantity means. ``True`` (signed) centres the colour range and the y range
    # on zero and draws a diverging map. ``False`` (positive) draws a sequential map
    # between the extremes. ``None`` (a quantity the code does not know) decides once
    # from the data of the whole figure (``scale.resolve_signed``).
    symmetric: bool | None = None
    # Replace the difference row of a 2-D pair by ``log10|error|``.
    error_log_scale: bool = False
    # The channels to draw, in that order. ``None`` draws every channel.
    channel_indices: tuple[int, ...] | None = None
    # ``(axis, index)``: cut a 2-D (or 3-D) dataset at ``index`` along the spatial axis
    # ``axis`` and draw it as lines. ``None`` draws the 2-D dataset as heatmaps.
    line_out: tuple[int, int] | None = None


def _heatmap(
    plane: np.ndarray, scale: ColorScale, *, title: str = "", ylabel: str = ""
) -> HeatmapPanel:
    """A heatmap panel of the ``(nx, ny)`` plane, transposed to ``(ny, nx)``."""
    values = plane.T
    return HeatmapPanel(
        title=title,
        values=values,
        x_edges=unit_edges(values.shape[1]),
        y_edges=unit_edges(values.shape[0]),
        scale=scale,
        ylabel=ylabel,
    )


def comparison_figure(
    data: Sequence[np.ndarray], label: str, options: ComparisonOptions
) -> FigureSpec:
    """
    Build the figure of one prediction, or of a prediction and its target.

    Args:
        data: ``[prediction]`` or ``[prediction, target]``. Each array is
            ``(C, *spatial)`` with one or two spatial axes. Leading non-spatial axes are
            flattened to channels (:func:`flatten_non_spatial_axes`).
        label: Name of the quantity, the panel title.
        options: How the figure reads its data.

    Returns:
        The figure spec.

    Raises:
        ValueError: If ``data`` does not hold one or two arrays. If an array has no
            spatial axis. If the prediction and target differ in shape. If the data have
            more than two spatial axes.
    """
    if not 1 <= len(data) <= 2:
        raise ValueError(f"a comparison draws one or two datasets, got {len(data)}")
    arrays = [flatten_non_spatial_axes(np.asarray(d, dtype=np.float64)) for d in data]
    if arrays[0].ndim < 2:
        raise ValueError(
            f"a comparison needs a spatial axis; got shape {arrays[0].shape}"
        )
    if len(arrays) == 2 and arrays[0].shape != arrays[1].shape:
        raise ValueError(
            f"prediction {arrays[0].shape} and target {arrays[1].shape} differ in shape"
        )
    if options.line_out is not None:
        axis, index = options.line_out
        arrays = [np.moveaxis(a, axis - (a.ndim - 1), 0)[index] for a in arrays]
    channels = list(range(arrays[0].shape[0]))
    if options.channel_indices is not None:
        channels = list(options.channel_indices)
        arrays = [a[channels] for a in arrays]
    selected = options.channel_indices is not None or len(channels) > 1
    signed = resolve_signed(options.symmetric, arrays)

    match arrays[0].ndim - 1:
        case 1:
            return _line_figure(arrays, label, channels, selected, signed)
        case 2 if len(arrays) == 2:
            return _pair_figure(
                arrays[0], arrays[1], label, channels, selected, signed, options
            )
        case 2:
            return _lone_figure(arrays[0], label, channels, selected, signed)
        case n_spatial:
            raise ValueError(f"cannot draw {n_spatial} spatial axes as a comparison")


def _channel_title(label: str, channel: int, selected: bool) -> str:
    return f"{label} (ch {channel})" if selected else label


def _line_figure(
    arrays: list[np.ndarray],
    label: str,
    channels: list[int],
    selected: bool,
    signed: bool,
) -> FigureSpec:
    x = np.arange(arrays[0].shape[1], dtype=np.float64)
    styles = [PREDICTION, TARGET][: len(arrays)]
    rows = []
    for row, channel in enumerate(channels):
        rows.append(
            (
                LinePanel(
                    title=_channel_title(label, channel, selected),
                    x=x,
                    series=tuple(
                        style.series(a[row])
                        for a, style in zip(arrays, styles, strict=True)
                    ),
                    y_lim=padded_limits([a[row] for a in arrays], symmetric=signed),
                ),
            )
        )
    return sized_figure(
        tuple(rows),
        legend=tuple(style.legend_entry() for style in styles),
    )


def _lone_figure(
    pred: np.ndarray,
    label: str,
    channels: list[int],
    selected: bool,
    signed: bool,
) -> FigureSpec:
    rows: list[tuple[Panel, ...]] = []
    for row, channel in enumerate(channels):
        scale = scale_for(signed, [pred[row]])
        rows.append(
            (
                _heatmap(
                    pred[row], scale, title=_channel_title(label, channel, selected)
                ),
            )
        )
    return sized_figure(tuple(rows))


def _pair_figure(
    pred: np.ndarray,
    target: np.ndarray,
    label: str,
    channels: list[int],
    selected: bool,
    signed: bool,
    options: ComparisonOptions,
) -> FigureSpec:
    if options.error_log_scale:
        error = np.log10(np.maximum(np.abs(target - pred), dtype_tiny(pred)))
        error_label, error_signed = "log10|error|", False
    else:
        error = target - pred
        error_label, error_signed = "Difference", True

    rows: tuple[list[Panel], list[Panel], list[Panel]] = ([], [], [])
    for column, channel in enumerate(channels):
        shared = scale_for(signed, [pred[column], target[column]], percentile=True)
        error_scale = scale_for(error_signed, [error[column]], percentile=True)
        title = f"{label} : {channel}" if selected else label
        for row, (plane, scale, name) in enumerate(
            (
                (pred[column], shared, PREDICTION.label),
                (target[column], shared, TARGET.label),
                (error[column], error_scale, error_label),
            )
        ):
            rows[row].append(
                _heatmap(
                    plane,
                    scale,
                    title=title if row == 0 else "",
                    ylabel=name if column == 0 else "",
                )
            )
    return sized_figure(tuple(tuple(row) for row in rows), panel_in=PAIR_PANEL_IN)


def flatten_non_spatial_axes(arr: np.ndarray) -> np.ndarray:
    """
    Flatten the leading non-spatial axes of an array into channels.

    The function keeps the spatial axes intact. It serves MHD lattice population
    tensors, such as ``Gmag`` of shape ``(2, Q, Nx, Ny)``, so that heatmaps and
    line-outs use a channel-first layout.

    - ``(C, X)`` and ``(C, X, Y)`` stay unchanged.
    - ``(..., X, Y)`` with at least two leading axes becomes ``(C_flat, X, Y)``.

    Args:
        arr: Array with trailing spatial axes.

    Returns:
        The array in the layout above.
    """
    arr = np.asarray(arr)
    if arr.ndim <= 3:
        return arr
    return arr.reshape(-1, arr.shape[-2], arr.shape[-1])
