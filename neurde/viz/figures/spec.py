# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a static figure shows, without a plotting library.

A builder (:mod:`neurde.viz.figures.build`) turns data into a :class:`FigureSpec`. Every
backend (:mod:`neurde.viz.figures.backends`) draws every element of it. One spec shows
the same data the same way on matplotlib and on Plotly. Only numpy arrays and plain
values appear here.

Orientation is fixed for every heatmap. ``values`` is ``(ny, nx)`` with row 0 at the
lowest y. The x axis runs right and the y axis runs up.

The builders and the backends both import the spec. It is a separate file so that
neither side imports the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neurde.config.components.plots import YScale

# Width of the linear core of a ``"symlog"`` axis, in decades (matplotlib's ``linscale``).
SYMLOG_LINSCALE = 0.7

# Opacity of a boundary tint; an ``interior`` layer is lighter than a ``surface`` one.
SURFACE_TINT_ALPHA = 0.40
INTERIOR_TINT_ALPHA = 0.28

# Opacity of the swatch of a boundary tint in a legend (both backends).
LEGEND_PATCH_ALPHA = 0.45

# Width (points) of a line unless a series says another: matplotlib's default.
LINE_WIDTH_PT = 1.5

# The level between 0 and 1 of a boolean mask stored as numbers: a value above it is
# inside the mask, and the iso-line at it outlines a 0/1 mask.
MASK_LEVEL = 0.5


def unit_edges(n: int) -> np.ndarray:
    """
    Return the edges of ``n`` unit cells centred on the integers.

    The edges run from ``-0.5`` to ``n - 0.5``.

    Args:
        n: Number of cells.

    Returns:
        The edges, shape ``(n + 1,)``.
    """
    return np.arange(n + 1) - 0.5


@dataclass(frozen=True, slots=True)
class ColorScale:
    """
    A matplotlib colormap name and the resolved limits it spans.

    Args:
        cmap: Name of a matplotlib colormap.
        vmin: Lower colour limit, in the units of the data. Less than ``vmax``.
        vmax: Upper colour limit, in the units of the data.
    """

    cmap: str
    vmin: float
    vmax: float


@dataclass(frozen=True, slots=True)
class Overlay:
    """
    A boundary layer over a heatmap panel.

    ``key`` identifies the style. A legend lists the layers of one style once. A layer
    is drawn as its tint, its ``hatch`` and an outline.

    Args:
        mask: Boolean array ``(ny, nx)`` like the values of the panel. ``True`` marks a
            cell inside the layer.
        key: Identifier of the style.
        label: Legend text of the layer.
        color: Colour of the tint, the hatch and the outline.
        hatch: A matplotlib hatch string, or ``None`` for no hatch.
        kind: ``"interior"`` for volumetric layers and ``"surface"`` otherwise.
    """

    mask: np.ndarray
    key: str
    label: str
    color: str
    hatch: str | None
    kind: str

    @property
    def alpha(self) -> float:
        """The tint opacity, lower for an ``interior`` layer."""
        return INTERIOR_TINT_ALPHA if self.kind == "interior" else SURFACE_TINT_ALPHA


@dataclass(frozen=True, slots=True)
class HeatmapPanel:
    """
    One heatmap with its own colourbar.

    The axes show the cell edges, or ``x_lim`` and ``y_lim`` where set. With ``aspect``
    ``"equal"`` one data unit is as long along x as along y. With ``"auto"`` the heatmap
    fills the panel.

    Args:
        title: Panel title.
        values: Heatmap values, shape ``(ny, nx)``.
        x_edges: Uniformly spaced cell edges along x, ``nx + 1`` values.
        y_edges: Uniformly spaced cell edges along y, ``ny + 1`` values.
        scale: Colormap and colour limits.
        colorbar_label: Label of the colourbar.
        xlabel: Label of the x axis.
        ylabel: Label of the y axis.
        overlays: Boundary layers drawn over the heatmap. Each mask has the shape of
            ``values``.
        caption: A note in the upper-left corner of the panel.
        colorbar: ``False`` where the figure draws one colourbar for all panels
            (:attr:`FigureSpec.colorbar_label`).
        x_lim: Interval of x that the axis shows. ``None`` shows all ``x_edges``.
        y_lim: Interval of y that the axis shows. ``None`` shows all ``y_edges``.
        aspect: ``"equal"`` or ``"auto"``.

    Raises:
        ValueError: If the edges do not bound ``values``, or an overlay mask does not
            have the shape of ``values``.
    """

    title: str
    values: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    scale: ColorScale
    colorbar_label: str = ""
    xlabel: str = ""
    ylabel: str = ""
    overlays: tuple[Overlay, ...] = ()
    caption: str = ""
    colorbar: bool = True
    x_lim: tuple[float, float] | None = None
    y_lim: tuple[float, float] | None = None
    aspect: Literal["equal", "auto"] = "equal"

    @property
    def x_range(self) -> tuple[float, float]:
        """The x interval the axis shows."""
        return self.x_lim or (float(self.x_edges[0]), float(self.x_edges[-1]))

    @property
    def y_range(self) -> tuple[float, float]:
        """The y interval the axis shows."""
        return self.y_lim or (float(self.y_edges[0]), float(self.y_edges[-1]))

    def __post_init__(self) -> None:
        ny, nx = self.values.shape
        if self.x_edges.shape != (nx + 1,) or self.y_edges.shape != (ny + 1,):
            raise ValueError(
                f"edges {self.x_edges.shape}, {self.y_edges.shape} do not bound "
                f"values of shape {self.values.shape}"
            )
        for overlay in self.overlays:
            if overlay.mask.shape != self.values.shape:
                raise ValueError(
                    f"overlay mask {overlay.mask.shape} does not match "
                    f"values {self.values.shape}"
                )


type Dash = Literal["solid", "dash", "dot"]
type XScale = Literal["linear", "log"]


@dataclass(frozen=True, slots=True)
class Series:
    """
    A line over the ``x`` of its panel.

    Args:
        label: Legend text of the line.
        values: Line values, the shape of the ``x`` of the panel. A ``nan`` leaves a
            gap.
        color: Line colour.
        alpha: Opacity, from 0 to 1.
        dash: Dash style.
        width: Line width, in points.
    """

    label: str
    values: np.ndarray
    color: str
    alpha: float = 1.0
    dash: Dash = "solid"
    width: float = LINE_WIDTH_PT


@dataclass(frozen=True, slots=True)
class LinePanel:
    """
    Lines over a shared ``x``.

    The y axis spans ``y_lim``, in data units, also when ``y_scale`` is ``"log"`` or
    ``"symlog"``. The x axis spans ``x`` exactly. It is logarithmic when ``x_scale`` is
    ``"log"``, which needs ``0 < x``. A symlog axis is linear within ``±y_linthresh``
    and logarithmic outside (:func:`neurde.viz.figures.scale.symlog`). A log axis needs
    ``0 < y_lim``.

    Args:
        title: Panel title.
        x: Shared x values of every series.
        series: The lines. Each has the shape of ``x``.
        y_lim: Lower and upper limit of the y axis.
        y_scale: Scale of the y axis.
        y_linthresh: Half-width of the linear core of a symlog y axis, in data units.
        xlabel: Label of the x axis.
        ylabel: Label of the y axis.
        x_scale: Scale of the x axis.

    Raises:
        ValueError: If a log y axis has a lower limit that is not positive. If a log x
            axis has an ``x`` that is not positive. If ``y_linthresh`` is not positive.
            If a series does not have the shape of ``x``.
    """

    title: str
    x: np.ndarray
    series: tuple[Series, ...]
    y_lim: tuple[float, float]
    y_scale: YScale = "linear"
    y_linthresh: float = 1.0
    xlabel: str = ""
    ylabel: str = ""
    x_scale: XScale = "linear"

    def __post_init__(self) -> None:
        if self.y_scale == "log" and not 0.0 < self.y_lim[0]:
            raise ValueError(f"a log axis needs positive limits, got {self.y_lim}")
        if self.x_scale == "log" and not np.all(self.x > 0.0):
            raise ValueError("a log x axis needs positive x")
        if self.y_linthresh <= 0.0:
            raise ValueError(f"y_linthresh must be positive, got {self.y_linthresh}")
        for series in self.series:
            if series.values.shape != self.x.shape:
                raise ValueError(
                    f"series {series.label!r} {series.values.shape} does not match "
                    f"x {self.x.shape}"
                )


type Panel = HeatmapPanel | LinePanel


@dataclass(frozen=True, slots=True)
class LegendEntry:
    """
    A legend row.

    The row shows a ``line`` in ``color`` with ``dash``, or a filled ``patch``. A patch
    is hatched when ``hatch`` is set.

    Args:
        label: Legend text.
        color: Colour of the line or patch.
        kind: ``"line"`` or ``"patch"``.
        alpha: Opacity, from 0 to 1.
        hatch: A matplotlib hatch string, or ``None`` for no hatch.
        dash: Dash style of a line.
    """

    label: str
    color: str
    kind: Literal["line", "patch"]
    alpha: float = 1.0
    hatch: str | None = None
    dash: Dash = "solid"


@dataclass(frozen=True, slots=True)
class SeriesStyle:
    """
    How one role of a comparison is drawn as a line: its name, colour and opacity.

    Args:
        label: Legend text of the role.
        color: Line colour.
        alpha: Opacity, from 0 to 1.
    """

    label: str
    color: str
    alpha: float = 1.0

    def series(self, values: np.ndarray) -> Series:
        """
        Return the line of the given values in this style.

        Args:
            values: Line values, the shape of the ``x`` of the panel.

        Returns:
            A solid line with the label, colour and opacity of the style.
        """
        return Series(self.label, values, self.color, self.alpha)

    def legend_entry(self) -> LegendEntry:
        """
        Return the legend row of this style.

        Returns:
            A ``"line"`` entry with the label, colour and opacity of the style.
        """
        return LegendEntry(self.label, self.color, "line", self.alpha)


# The roles lines are drawn in: a surrogate's prediction against its target, a solver
# against the analytic reference it is checked with.
PREDICTION = SeriesStyle("Prediction", "blue")
TARGET = SeriesStyle("Target", "black", 0.5)
SOLVER = SeriesStyle("Solver", "#c43c39")
REFERENCE = SeriesStyle("Reference", "#545454", 0.9)


@dataclass(frozen=True, slots=True)
class FigureSpec:
    """
    A grid of panels with one legend, and the size of the figure.

    The size is in inches. A backend draws :data:`~neurde.viz.figures.layout.PX_PER_INCH`
    pixels per inch. With ``shared_axes``, only the bottom panel of a column carries x
    tick labels. Only the leftmost panel of a row carries y tick labels.
    ``colorbar_label`` asks for one colourbar for the whole figure instead of one for
    each panel. Every heatmap then has ``colorbar=False`` and the same scale.

    Args:
        grid: Panels by row and column. ``None`` leaves a cell empty.
        size: Width and height of the figure, in inches.
        title: Figure title.
        subtitle: A line under the title.
        legend: Legend rows of the figure.
        shared_axes: Whether panels share tick labels as described above.
        colorbar_label: Label of the one shared colourbar, or ``None`` for none.

    Raises:
        ValueError: If the grid has no row or its rows differ in length. If
            ``colorbar_label`` is set and the figure has no heatmap, or a heatmap has a
            colourbar or a different scale.
    """

    grid: tuple[tuple[Panel | None, ...], ...]
    size: tuple[float, float]
    title: str = ""
    subtitle: str = ""
    legend: tuple[LegendEntry, ...] = ()
    shared_axes: bool = True
    colorbar_label: str | None = None

    def __post_init__(self) -> None:
        if not self.grid or len({len(row) for row in self.grid}) != 1:
            raise ValueError("a figure grid needs at least one row of equal length")
        if self.colorbar_label is not None:
            heatmaps = [
                p for row in self.grid for p in row if isinstance(p, HeatmapPanel)
            ]
            if not heatmaps:
                raise ValueError("a shared colourbar needs a heatmap")
            if any(p.colorbar or p.scale != heatmaps[0].scale for p in heatmaps):
                raise ValueError(
                    "with a shared colourbar every heatmap has colorbar=False and "
                    "one scale"
                )
