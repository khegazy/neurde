# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How big a static figure is: one size policy for every builder and backend.

A panel keeps the aspect of its data. A heatmap has the ``x`` extent over the ``y``
extent of its axes. A line panel has :data:`LINE_ASPECT`. The panel area is that of a
square of side ``panel_in``. Its long side stays within :data:`MAX_SIDE_IN`. Its short
side reaches at least :data:`MIN_SIDE_IN`. A domain more elongated than that keeps its
aspect. The figure grows or the panel shrinks, and the panel is never letterboxed in a
square.

The figure is the panels plus fixed margins for titles, tick labels, colourbars and the
legend (:func:`margins`). The Plotly backend places its axes by the same margins, so a
panel there fills the cell the policy gave it. The constrained layout of matplotlib has
the same room.

The builders and the Plotly backend import this one policy, and ``video.py`` imports
``PX_PER_INCH``. A separate file keeps the size rules in one place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from neurde.viz.figures.spec import (
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Panel,
)

# A backend draws this many pixels per inch.
PX_PER_INCH = 100

# Side of the square whose area a panel has (inches), unless a builder asks for another.
PANEL_IN = 4.0
# Width over height of a line panel.
LINE_ASPECT = 4.0 / 3.0
MIN_SIDE_IN = 1.2
MAX_SIDE_IN = 12.0

# Each piece of chrome has the room it needs and no more; Plotly places its axes by these
# fixed margins, and a figure whose margins are too wide or too narrow shows it at once.
LEFT_IN = 0.45  # y tick labels
YLABEL_IN = 0.25
RIGHT_IN = 0.1
BAR_IN = 0.6  # a colourbar and its tick labels, right of its panel
BAR_LABEL_IN = 0.3  # the title of a colourbar
BOTTOM_IN = 0.3  # x tick labels
XLABEL_IN = 0.2
TOP_IN = 0.15
PANEL_TITLE_IN = 0.3
TITLE_IN = 0.35
SUBTITLE_IN = 0.24
LEGEND_IN = 1.7
GAP_IN = 0.3  # between two columns, and the clearance of a colourbar from the next
GAP_ROW_IN = 0.15  # between two rows


@dataclass(frozen=True, slots=True)
class Margins:
    """
    Fixed room around and between the panels of a figure, in inches.

    Args:
        left: Room left of the panels.
        right: Room right of the panels.
        top: Room above the panels.
        bottom: Room below the panels.
        gap_h: Room between two columns.
        gap_v: Room between two rows.
    """

    left: float
    right: float
    top: float
    bottom: float
    gap_h: float
    gap_v: float


def margins(
    grid: tuple[tuple[Panel | None, ...], ...],
    *,
    title: bool = False,
    subtitle: bool = False,
    legend: bool = False,
    shared_axes: bool = True,
    shared_colorbar: bool = False,
) -> Margins:
    """
    Return the margins of a figure.

    Args:
        grid: Panels by row and column. ``None`` is an empty cell.
        title: Whether the figure has a title.
        subtitle: Whether the figure has a subtitle.
        legend: Whether a legend sits right of the panels.
        shared_axes: The value of :attr:`FigureSpec.shared_axes`.
        shared_colorbar: Whether one colourbar serves all panels. Otherwise each heatmap
            with ``colorbar`` has its own.

    Returns:
        The margins of the figure.
    """
    panels = [p for row in grid for p in row if p is not None]
    own_bars = [p for p in panels if isinstance(p, HeatmapPanel) and p.colorbar]
    bar_room = BAR_IN + BAR_LABEL_IN * any(p.colorbar_label for p in own_bars)
    if shared_colorbar:
        bar_room = BAR_IN + BAR_LABEL_IN
    lower_titles = any(p.title for row in grid[1:] for p in row if p is not None)
    ticks_h = LEFT_IN + YLABEL_IN * any(p.ylabel for p in panels)
    ticks_v = BOTTOM_IN + XLABEL_IN * any(p.xlabel for p in grid[-1] if p is not None)
    return Margins(
        left=ticks_h,
        right=RIGHT_IN
        + (bar_room if own_bars or shared_colorbar else 0.0)
        + (LEGEND_IN if legend else 0.0),
        top=TOP_IN
        + PANEL_TITLE_IN * any(p.title for p in grid[0] if p is not None)
        + TITLE_IN * title
        + SUBTITLE_IN * subtitle,
        bottom=ticks_v,
        gap_h=GAP_IN
        + (bar_room if own_bars else 0.0)
        + (0.0 if shared_axes else ticks_h),
        gap_v=GAP_ROW_IN
        + PANEL_TITLE_IN * lower_titles
        + (0.0 if shared_axes else ticks_v),
    )


def panel_aspect(panel: Panel) -> float:
    """
    Return the width over the height of a panel.

    For a heatmap, this is the aspect of its data.

    Args:
        panel: A heatmap or line panel.

    Returns:
        The width over the height.
    """
    if isinstance(panel, LinePanel):
        return LINE_ASPECT
    (x0, x1), (y0, y1) = panel.x_range, panel.y_range
    return (x1 - x0) / (y1 - y0)


def panel_size(aspect: float, panel_in: float = PANEL_IN) -> tuple[float, float]:
    """
    Return the width and height of a panel of the given aspect, in inches.

    The panel has the area of a square of side ``panel_in``. The function scales it, and
    keeps the aspect, to the limits in the module header.

    Args:
        aspect: Width over height.
        panel_in: Side of the square that has the area of the panel, in inches.

    Returns:
        The width and the height, in inches.
    """
    width, height = panel_in * math.sqrt(aspect), panel_in / math.sqrt(aspect)
    scale = 1.0
    if min(width, height) < MIN_SIDE_IN:
        scale = MIN_SIDE_IN / min(width, height)
    if max(width, height) * scale > MAX_SIDE_IN:
        scale = MAX_SIDE_IN / max(width, height)
    return width * scale, height * scale


def figure_size(
    grid: tuple[tuple[Panel | None, ...], ...],
    *,
    panel_in: float = PANEL_IN,
    title: bool = False,
    subtitle: bool = False,
    legend: bool = False,
    shared_axes: bool = True,
    shared_colorbar: bool = False,
) -> tuple[float, float]:
    """
    Return the width and height of a figure of a grid, in inches.

    Each column is as wide as its widest panel and each row as tall as its tallest
    (:func:`panel_size`). The function adds the :func:`margins`.

    Args:
        grid: Panels by row and column. ``None`` is an empty cell.
        panel_in: Side of the square that has the area of a panel, in inches.
        title: Whether the figure has a title.
        subtitle: Whether the figure has a subtitle.
        legend: Whether a legend sits right of the panels.
        shared_axes: The value of :attr:`FigureSpec.shared_axes`.
        shared_colorbar: Whether one colourbar serves all panels.

    Returns:
        The width and the height, in inches.
    """
    rows, cols = len(grid), len(grid[0])
    sizes = [
        [None if p is None else panel_size(panel_aspect(p), panel_in) for p in row]
        for row in grid
    ]
    square = panel_size(1.0, panel_in)
    col_widths = [
        max((s[0] for row in sizes if (s := row[c]) is not None), default=square[0])
        for c in range(cols)
    ]
    row_heights = [
        max((s[1] for s in row if s is not None), default=square[1]) for row in sizes
    ]
    m = margins(
        grid,
        title=title,
        subtitle=subtitle,
        legend=legend,
        shared_axes=shared_axes,
        shared_colorbar=shared_colorbar,
    )
    return (
        m.left + sum(col_widths) + (cols - 1) * m.gap_h + m.right,
        m.top + sum(row_heights) + (rows - 1) * m.gap_v + m.bottom,
    )


def sized_figure(
    grid: tuple[tuple[Panel | None, ...], ...],
    *,
    panel_in: float = PANEL_IN,
    title: str = "",
    subtitle: str = "",
    legend: tuple[LegendEntry, ...] = (),
    shared_axes: bool = True,
    colorbar_label: str | None = None,
) -> FigureSpec:
    """
    Build a :class:`FigureSpec` of a grid at its :func:`figure_size`.

    Args:
        grid: Panels by row and column. ``None`` is an empty cell.
        panel_in: Side of the square that has the area of a panel, in inches.
        title: Figure title. An empty string means none.
        subtitle: A line under the title. An empty string means none.
        legend: Legend rows of the figure.
        shared_axes: The value of :attr:`FigureSpec.shared_axes`.
        colorbar_label: Label of the one shared colourbar, or ``None`` for none.

    Returns:
        The figure spec.
    """
    return FigureSpec(
        grid=grid,
        size=figure_size(
            grid,
            panel_in=panel_in,
            title=bool(title),
            subtitle=bool(subtitle),
            legend=bool(legend),
            shared_axes=shared_axes,
            shared_colorbar=colorbar_label is not None,
        ),
        title=title,
        subtitle=subtitle,
        legend=legend,
        shared_axes=shared_axes,
        colorbar_label=colorbar_label,
    )
