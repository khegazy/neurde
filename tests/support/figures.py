# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Read what a rendered figure draws, backend by backend, in one comparable form.

`panel_contents(figure)` returns one entry per panel, in grid order (rows top to bottom,
then columns left to right): the plotted array, the colour limits, the colormap, the
captions, the caption note, the axis ranges and the overlays (and the hatch of each that
has one) of a heatmap; the lines, axis labels, y scale and y range of a line panel. A
matplotlib figure is read through its axes, images and lines; a Plotly figure through
its traces, layout axes and annotations. Both read the same facts, so the parity tests
compare `panel_contents(render_matplotlib)` with `panel_contents(render_plotly)` of one
spec. No browser is involved: Plotly figures are data until exported.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path
from neurde.viz.figures.backends.base import BackendName, PlotFigure
from neurde.viz.figures.backends.plotly import HATCH_TILE_PX, POINTS_PER_INCH
from neurde.viz.figures.layout import PX_PER_INCH
from neurde.viz.figures.scale import symlog_inverse
from neurde.viz.figures.spec import FigureSpec

COLOUR_PROBES = (0.0, 0.5, 1.0)
_DASHES = {"-": "solid", "--": "dash", ":": "dot"}
BACKENDS: list[BackendName] = ["matplotlib", "plotly"]

type Render = Callable[[BackendName, FigureSpec], PlotFigure]


@dataclass(frozen=True)
class HeatmapContents:
    array: np.ndarray
    vmin: float
    vmax: float
    cmap: str
    colours: tuple[str, ...]
    title: str
    xlabel: str
    ylabel: str
    overlays: int
    hatches: tuple[str, ...]
    caption: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]


@dataclass(frozen=True)
class LineContents:
    title: str
    lines: tuple[tuple[str, str, float, tuple[float, ...], tuple[float, ...]], ...]
    y_lim: tuple[float, float]
    y_scale: str
    x_lim: tuple[float, float]
    xlabel: str
    ylabel: str
    x_scale: str
    styles: tuple[tuple[str, float], ...]
    """The dash and the width in points of each line."""


type PanelContents = HeatmapContents | LineContents


_TEXT_TOKEN = re.compile(r"(\\text\{(?:\\.|[^{}\\])*\})")
_UNESCAPES = ((r"\textbackslash{}", "\\"), (r"\^{}", "^"), (r"\~{}", "~"))


def mathtext(text: str | None) -> str:
    """
    The text a spec holds, from the text Plotly was given.

    Plotly typesets a string with
    ``$...$`` as one formula, so the backend wraps the text between formulas in
    ``\\text{}``; this undoes it, and leaves any other string alone.
    """
    text = text or ""
    if not (text.startswith("$") and text.endswith("$") and "\\text{" in text):
        return text
    pieces = []
    for token in _TEXT_TOKEN.split(text[1:-1]):
        if token.startswith("\\text{") and _TEXT_TOKEN.fullmatch(token):
            plain = token[len("\\text{") : -1]
            for escaped, original in _UNESCAPES:
                plain = plain.replace(escaped, original)
            pieces.append(re.sub(r"\\([{}%#&_])", r"\1", plain))
        elif token:
            pieces.append(f"${token}$")
    return "".join(pieces)


def _interval(limits: tuple[float, float]) -> tuple[float, float]:
    low, high = limits
    return float(low), float(high)


def _heatmap_array(values: object) -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.asarray(values, dtype=float), np.nan))


def _dash(line: Line2D) -> str:
    """The dash of a matplotlib line, in the spec's words."""
    style = line.get_linestyle()
    assert isinstance(style, str)
    return _DASHES[style]


def matplotlib_panel_contents(fig: Figure) -> list[PanelContents]:
    """The panels of a matplotlib figure: its axes that hold an image or lines."""
    panels: list[tuple[tuple[int, int], PanelContents]] = []
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if spec is None or not (ax.images or ax.lines):
            continue
        position = (spec.rowspan.start, spec.colspan.start)
        if ax.images:
            image = ax.images[0]
            cmap = image.get_cmap()
            vmin, vmax = image.get_clim()
            contents: PanelContents = HeatmapContents(
                array=_heatmap_array(image.get_array()),
                vmin=vmin,
                vmax=vmax,
                cmap=cmap.name,
                colours=tuple(to_hex(cmap(t)) for t in COLOUR_PROBES),
                title=ax.get_title(),
                xlabel=ax.get_xlabel(),
                ylabel=ax.get_ylabel(),
                overlays=len(ax.images) - 1,
                hatches=tuple(
                    hatch
                    for fill in ax.collections
                    if isinstance(fill, ContourSet)
                    for hatch in fill.hatches
                    if hatch
                ),
                caption="".join(t.get_text() for t in ax.texts),
                x_range=_interval(ax.get_xlim()),
                y_range=_interval(ax.get_ylim()),
            )
        else:
            y_low, y_high = ax.get_ylim()
            x_low, x_high = ax.get_xlim()
            contents = LineContents(
                title=ax.get_title(),
                lines=tuple(
                    (
                        str(line.get_label()),
                        to_hex(line.get_color()),
                        float(line.get_alpha() or 1.0),
                        tuple(np.asarray(line.get_xdata(), dtype=float)),
                        tuple(np.asarray(line.get_ydata(), dtype=float)),
                    )
                    for line in ax.lines
                ),
                y_lim=(float(y_low), float(y_high)),
                y_scale=ax.get_yscale(),
                x_lim=(float(x_low), float(x_high)),
                xlabel=ax.get_xlabel(),
                ylabel=ax.get_ylabel(),
                x_scale=ax.get_xscale(),
                styles=tuple(
                    (_dash(line), float(line.get_linewidth())) for line in ax.lines
                ),
            )
        panels.append((position, contents))
    return [contents for _, contents in sorted(panels, key=lambda p: p[0])]


def _axis_number(axis_id: str | None) -> int:
    """``x`` -> 1, ``x2`` -> 2: the subplot a trace sits on."""
    suffix = (axis_id or "x")[1:]
    return int(suffix) if suffix else 1


def _layout_axis(fig: go.Figure, letter: str, number: int) -> go.layout.XAxis:
    return fig.layout[f"{letter}axis{'' if number == 1 else number}"]


def plotly_panel_contents(fig: go.Figure) -> list[PanelContents]:
    """The panels of a Plotly figure: its subplots that hold a heatmap or lines."""
    numbers = sorted({_axis_number(trace.xaxis) for trace in fig.data})
    panels: list[PanelContents] = []
    for number in numbers:
        on_axes = [t for t in fig.data if _axis_number(t.xaxis) == number]
        x_axis = _layout_axis(fig, "x", number)
        y_axis = _layout_axis(fig, "y", number)
        domain_ref = f"x{'' if number == 1 else number} domain"
        notes = [a for a in fig.layout.annotations if a.xref == domain_ref]
        title = mathtext("".join(a.text for a in notes if a.name == "title"))
        caption = mathtext("".join(a.text for a in notes if a.name == "caption"))
        heatmaps = [
            t for t in on_axes if isinstance(t, go.Heatmap) and t.meta is not None
        ]
        lines = [t for t in on_axes if isinstance(t, go.Scatter) and not t.showlegend]
        if heatmaps:
            trace = heatmaps[0]
            stops = {round(stop, 6): colour for stop, colour in trace.colorscale}
            panels.append(
                HeatmapContents(
                    array=np.asarray(trace.z, dtype=float),
                    vmin=trace.zmin,
                    vmax=trace.zmax,
                    cmap=trace.meta,
                    colours=tuple(to_hex(stops[t]) for t in COLOUR_PROBES),
                    title=title,
                    xlabel=mathtext(x_axis.title.text),
                    ylabel=mathtext(y_axis.title.text),
                    overlays=sum(isinstance(t, go.Contour) for t in on_axes),
                    hatches=tuple(
                        t.fillpattern.shape * round(HATCH_TILE_PX / t.fillpattern.size)
                        for t in on_axes
                        if isinstance(t, go.Scatter)
                        and t.fill == "toself"
                        and not t.showlegend
                    ),
                    caption=caption,
                    x_range=tuple(x_axis.range),
                    y_range=tuple(y_axis.range),
                )
            )
        elif lines:
            log = y_axis.type == "log"
            low, high = y_axis.range
            linthresh = lines[0].meta
            if linthresh is not None:
                low, high = symlog_inverse(np.array([low, high]), linthresh)
            panels.append(
                LineContents(
                    title=title,
                    lines=tuple(
                        (
                            t.name,
                            to_hex(t.line.color),
                            float(1.0 if t.opacity is None else t.opacity),
                            tuple(np.asarray(t.x, dtype=float)),
                            tuple(
                                np.asarray(
                                    t.y if t.customdata is None else t.customdata,
                                    dtype=float,
                                )
                            ),
                        )
                        for t in lines
                    ),
                    y_lim=(10.0**low, 10.0**high) if log else (low, high),
                    y_scale="log"
                    if log
                    else "linear"
                    if linthresh is None
                    else "symlog",
                    x_lim=tuple(10.0**v for v in x_axis.range)
                    if x_axis.type == "log"
                    else tuple(x_axis.range),
                    xlabel=mathtext(x_axis.title.text),
                    ylabel=mathtext(y_axis.title.text),
                    x_scale="log" if x_axis.type == "log" else "linear",
                    styles=tuple(
                        (
                            t.line.dash or "solid",
                            t.line.width * POINTS_PER_INCH / PX_PER_INCH,
                        )
                        for t in lines
                    ),
                )
            )
    return panels


def panel_contents(figure: Figure | go.Figure) -> list[PanelContents]:
    """The panels of a figure from either backend."""
    if isinstance(figure, go.Figure):
        return plotly_panel_contents(figure)
    return matplotlib_panel_contents(figure)


def panel_boxes(figure: Figure | go.Figure) -> list[tuple[float, float]]:
    """The ``(width, height)`` in pixels of the plotting area of each panel, in the
    order of :func:`panel_contents`: the axes of a matplotlib figure once drawn, the
    domains of a Plotly one (as fractions of the figure inside its margins)."""
    if isinstance(figure, go.Figure):
        margin = figure.layout.margin
        plot_w = figure.layout.width - margin.l - margin.r
        plot_h = figure.layout.height - margin.t - margin.b
        boxes = []
        for number in sorted({_axis_number(trace.xaxis) for trace in figure.data}):
            (x0, x1) = _layout_axis(figure, "x", number).domain
            (y0, y1) = _layout_axis(figure, "y", number).domain
            boxes.append(((x1 - x0) * plot_w, (y1 - y0) * plot_h))
        return boxes
    FigureCanvasAgg(figure).draw()
    placed = [
        (spec, ax)
        for ax in figure.axes
        if (spec := ax.get_subplotspec()) is not None and (ax.images or ax.lines)
    ]
    ordered = sorted(placed, key=lambda p: (p[0].rowspan.start, p[0].colspan.start))
    return [
        (ax.get_window_extent().width, ax.get_window_extent().height)
        for _, ax in ordered
    ]


def panel_extent(figure: go.Figure) -> tuple[float, float]:
    """The fractions of the width and of the height of the figure inside its margins
    that the panels of a Plotly figure span, first domain edge to last."""
    domains = [
        (_layout_axis(figure, "x", n).domain, _layout_axis(figure, "y", n).domain)
        for n in sorted({_axis_number(trace.xaxis) for trace in figure.data})
    ]
    xs = [edge for x, _ in domains for edge in x]
    ys = [edge for _, y in domains for edge in y]
    return max(xs) - min(xs), max(ys) - min(ys)


def filled_cells(
    trace: go.Scatter, x_edges: np.ndarray, y_edges: np.ndarray
) -> np.ndarray:
    """
    The ``(ny, nx)`` mask of the cells a filled polygon trace covers, as a viewer fills
    it: a cell is covered when the polygons around its centre wind round it a non-zero
    number of times. The polygons of a trace are separated by NaN.
    """
    xs, ys = np.asarray(trace.x, dtype=float), np.asarray(trace.y, dtype=float)
    ends = np.flatnonzero(np.isnan(xs))
    centres = np.array(
        [
            (0.5 * (x0 + x1), 0.5 * (y0 + y1))
            for y0, y1 in zip(y_edges[:-1], y_edges[1:], strict=True)
            for x0, x1 in zip(x_edges[:-1], x_edges[1:], strict=True)
        ]
    )
    winding = np.zeros(len(centres), dtype=int)
    for start, end in zip((0, *(ends[:-1] + 1)), ends, strict=True):
        ring = np.column_stack([xs[start:end], ys[start:end]])
        turn = np.sum(
            ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1]
        )
        winding += int(np.sign(turn)) * Path(ring).contains_points(centres)
    return (winding != 0).reshape(len(y_edges) - 1, len(x_edges) - 1)


def legend_labels(figure: Figure | go.Figure) -> list[str]:
    """The legend entries of a figure from either backend, in order."""
    if isinstance(figure, go.Figure):
        return [t.name for t in figure.data if t.showlegend]
    return [text.get_text() for legend in figure.legends for text in legend.get_texts()]


def figure_title(figure: Figure | go.Figure) -> str:
    """The title above all panels of a figure from either backend (its subtitle on a
    second line)."""
    if isinstance(figure, go.Figure):
        subtitle = [a.text for a in figure.layout.annotations if a.name == "subtitle"]
        return "\n".join(
            [mathtext(figure.layout.title.text), *map(mathtext, subtitle)]
        ).strip("\n")
    return figure.get_suptitle()


def colorbar_labels(figure: Figure | go.Figure) -> list[str]:
    """The label of every colourbar of a figure from either backend, in grid order."""
    if isinstance(figure, go.Figure):
        return [
            mathtext(t.colorbar.title.text)
            for t in figure.data
            if isinstance(t, go.Heatmap) and t.showscale
        ]
    bars = {
        id(image.colorbar): image.colorbar.ax.get_ylabel()
        for ax in figure.axes
        for image in ax.images
        if image.colorbar is not None
    }
    return list(bars.values())


def assert_same_panels(left: list[PanelContents], right: list[PanelContents]) -> None:
    """Two figures draw the same panels: same kind, array, limits, colours, captions."""
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert type(a) is type(b)
        if isinstance(a, HeatmapContents) and isinstance(b, HeatmapContents):
            np.testing.assert_array_equal(a.array, b.array)
            assert (a.vmin, a.vmax) == (b.vmin, b.vmax)
            assert (a.cmap, a.colours) == (b.cmap, b.colours)
            assert (a.title, a.xlabel, a.ylabel) == (b.title, b.xlabel, b.ylabel)
            assert a.overlays == b.overlays
            assert a.hatches == b.hatches
            assert a.caption == b.caption
            np.testing.assert_allclose(a.x_range, b.x_range, rtol=1e-12)
            np.testing.assert_allclose(a.y_range, b.y_range, rtol=1e-12)
        elif isinstance(a, LineContents) and isinstance(b, LineContents):
            assert (a.title, a.xlabel, a.ylabel) == (b.title, b.xlabel, b.ylabel)
            assert a.y_scale == b.y_scale
            np.testing.assert_allclose(a.y_lim, b.y_lim, rtol=1e-12)
            np.testing.assert_allclose(a.x_lim, b.x_lim, rtol=1e-12)
            assert a.x_scale == b.x_scale
            assert [s[0] for s in a.styles] == [s[0] for s in b.styles]
            np.testing.assert_allclose(
                [s[1] for s in a.styles], [s[1] for s in b.styles], rtol=1e-9
            )
            assert [line[:3] for line in a.lines] == [line[:3] for line in b.lines]
            for (*_, ax, ay), (*_, bx, by) in zip(a.lines, b.lines, strict=True):
                np.testing.assert_array_equal(ax, bx)
                np.testing.assert_array_equal(ay, by)
