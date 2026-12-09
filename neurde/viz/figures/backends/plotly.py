# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plotly backend: a spec is drawn as ``go.Heatmap`` and ``go.Scatter`` subplots.

Everything a spec says is drawn. Colour limits are explicit ``zmin`` and ``zmax``.
Colours are the matplotlib colormap sampled into a Plotly colorscale, so a map looks the
same on both backends. Every panel has its own colourbar, or the figure has the one it
asks for. Overlays are a tint, a hatch and an outline. Fonts and the placement of
colourbars and legend differ from matplotlib.

A hatch is a filled scatter trace over the polygons that bound the masked cells. It uses
the Plotly ``fillpattern`` (:func:`hatch_pattern` maps a matplotlib hatch string to it).
Plotly has no symlog axis. A symlog axis is a linear axis over the transformed values
with tick labels of the original ones.

``render`` builds the figure without a browser. :meth:`PlotlyBackend.save` exports a
static image (png, jpg, svg or pdf) through Kaleido (:mod:`neurde.viz.kaleido`), not an
interactive one. Every image starts a browser unless a :meth:`PlotlyBackend.session`
keeps one running for a loop of them.

``get_backend`` imports this file on request, so Plotly and Kaleido load only for a
caller that asks for them.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

import kaleido
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib import colormaps
from matplotlib.colors import to_hex
from plotly.subplots import make_subplots

from neurde.config.components.plots import VECTOR_FIGURE_FORMATS, FigureOutputConfig
from neurde.utils.fs import PathLike, as_path
from neurde.viz.figures.backends.base import PlotFigure
from neurde.viz.figures.layout import LEGEND_IN, PX_PER_INCH, SUBTITLE_IN, margins
from neurde.viz.figures.scale import symlog
from neurde.viz.figures.spec import (
    LEGEND_PATCH_ALPHA,
    MASK_LEVEL,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Overlay,
)
from neurde.viz.kaleido import ensure_kaleido

# A line width is in points, a Plotly one in pixels.
POINTS_PER_INCH = 72
# Stops of the matplotlib colormap sampled into a Plotly colorscale.
COLORSCALE_STOPS = 65
SUBTITLE_PX = round(SUBTITLE_IN * PX_PER_INCH)
# Font sizes (px) of the figure title, its subtitle, a panel title and a panel caption.
TITLE_PX = 14
SUBTITLE_FONT_PX = 13
PANEL_TITLE_FONT_PX = 12
CAPTION_FONT_PX = 10
# A guess at the width of one character of the figure title at ``TITLE_PX``: Plotly
# reports no text width without a browser, and a title wider than the plot widens the
# figure (letterboxing the panels, see the skill ``neurde-figures-backends``).
TITLE_CHAR_PX = 8
# Thickness of a colourbar and the gap between it and its panel (px).
COLORBAR_THICKNESS_PX = 12
COLORBAR_PAD_PX = 6
# Width (px) of the outline of an overlay and side (px) of a patch's legend marker.
OVERLAY_OUTLINE_PX = 1.5
LEGEND_MARKER_PX = 12
# How far the legend sits from the edge of the last panel, short of the margin it has.
LEGEND_CLEARANCE_PX = 10
# Pixel side of the repeating tile of a hatch of density 1 (``/``); ``//`` halves it.
HATCH_TILE_PX = 8
HATCH_SOLIDITY = 0.3
KOPTS_WARNING = "The kopts argument is ignored if using a server."


_TEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "%": r"\%",
        "#": r"\#",
        "&": r"\&",
        "_": r"\_",
        "^": r"\^{}",
        "~": r"\~{}",
    }
)


def _text(text: str) -> str:
    r"""
    ``text`` as Plotly shows it.

    MathJax typesets a string with math in ``$...$`` as a whole. The text around the
    math is therefore wrapped in ``\text{}``.

    Returns:
        The string to hand to Plotly.
    """
    parts = text.split("$")
    if len(parts) % 2 == 0 or len(parts) == 1:
        return text
    if len(parts) == 3 and not parts[0] and not parts[2]:
        return text
    typeset = (
        part if index % 2 else r"\text{" + part.translate(_TEX_ESCAPES) + "}"
        for index, part in enumerate(parts)
        if index % 2 or part
    )
    return "$" + "".join(typeset) + "$"


def _colorscale(cmap: str) -> list[list[float | str]]:
    """The matplotlib colormap ``cmap`` as a Plotly colorscale."""
    colormap = colormaps[cmap]
    return [
        [float(t), to_hex(colormap(t))] for t in np.linspace(0.0, 1.0, COLORSCALE_STOPS)
    ]


def _square_domains(
    panel: HeatmapPanel,
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    plot_px: tuple[float, float],
) -> tuple[list[float], list[float]]:
    """
    The centred part of a subplot cell where a data unit has equal x and y pixels.

    A heatmap cell is then drawn square, as on matplotlib. A panel that fills its cell
    exactly keeps the domain of the cell, not a rounding of it that leaves ``[0, 1]``.

    Returns:
        The x domain and the y domain.
    """
    data_w = panel.x_range[1] - panel.x_range[0]
    data_h = panel.y_range[1] - panel.y_range[0]
    cell_w, cell_h = (
        (x_domain[1] - x_domain[0]) * plot_px[0],
        (y_domain[1] - y_domain[0]) * plot_px[1],
    )
    px_per_unit = min(cell_w / data_w, cell_h / data_h)
    half_w = 0.5 * data_w * px_per_unit / plot_px[0]
    half_h = 0.5 * data_h * px_per_unit / plot_px[1]
    centre_x, centre_y = sum(x_domain) / 2, sum(y_domain) / 2
    return (
        [max(centre_x - half_w, x_domain[0]), min(centre_x + half_w, x_domain[1])],
        [max(centre_y - half_h, y_domain[0]), min(centre_y + half_h, y_domain[1])],
    )


def _centres(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def _axis_names(row: int, col: int, n_cols: int) -> tuple[str, str]:
    """The axis ids (``x2``, ``y2``) of subplot ``(row, col)``, numbered by rows."""
    number = (row - 1) * n_cols + col
    suffix = "" if number == 1 else str(number)
    return f"x{suffix}", f"y{suffix}"


_HATCH_SHAPES = {
    "/": "/",
    "\\": "\\",
    "x": "x",
    "X": "x",
    "-": "-",
    "|": "|",
    "+": "+",
    ".": ".",
}


def hatch_pattern(hatch: str, color: str) -> dict[str, object]:
    r"""
    Return the Plotly ``fillpattern`` of a matplotlib hatch string.

    The characters ``/ \ x - | + .`` are the shapes of the same names. A hatch that
    mixes ``/`` with ``\`` is ``x``. A hatch that mixes ``-`` with ``|`` is ``+``. As in
    matplotlib, a character repeated ``n`` times is ``n`` times as dense. The tile is
    then ``1/n`` as large. Plotly has no ``o O *``. The function draws such a hatch as
    ``/`` and warns once.

    Args:
        hatch: A matplotlib hatch string.
        color: Colour of the pattern.

    Returns:
        The ``fillpattern`` dict.
    """
    chars = set(hatch)
    if chars == {"/", "\\"}:
        shape = "x"
    elif chars == {"-", "|"}:
        shape = "+"
    elif len(chars) == 1 and hatch[0] in _HATCH_SHAPES:
        shape = _HATCH_SHAPES[hatch[0]]
    else:
        warnings.warn(
            f"Plotly cannot draw the hatch {hatch!r}; it is drawn as '/'", stacklevel=2
        )
        return hatch_pattern("/", color)
    density = max(Counter(hatch).values())
    return {
        "shape": shape,
        "fgcolor": color,
        "fgopacity": 1.0,
        "bgcolor": "rgba(0,0,0,0)",
        "size": HATCH_TILE_PX / density,
        "solidity": HATCH_SOLIDITY,
    }


def _mask_polygons(
    mask: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    The boundary of the ``True`` cells of ``mask`` as closed polygons.

    The mask is ``(ny, nx)``. The polygons lie on the cell edges, one after the other
    with a NaN between them. An outer boundary runs counter-clockwise and a hole
    clockwise, so a fill with non-zero winding leaves the holes empty. The function
    drops collinear vertices.

    Returns:
        The x and y coordinates of the polygons.
    """
    padded = np.pad(mask, 1)
    rows, cols = np.nonzero(mask)
    steps = {
        (0, 0, 1, 0): ~padded[rows, cols + 1],  # below the cell: along its bottom
        (1, 0, 1, 1): ~padded[rows + 1, cols + 2],  # right of it, upwards
        (1, 1, 0, 1): ~padded[rows + 2, cols + 1],  # above it, leftwards
        (0, 1, 0, 0): ~padded[rows + 1, cols],  # left of it, downwards
    }
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (i0, j0, i1, j1), open_side in steps.items():
        for col, row in zip(cols[open_side].tolist(), rows[open_side].tolist()):
            outgoing.setdefault((col + i0, row + j0), []).append((col + i1, row + j1))
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    while outgoing:
        start = next(iter(outgoing))
        loop = [start]
        vertex = start
        while True:
            heads = outgoing[vertex]
            following = heads.pop()
            if not heads:
                del outgoing[vertex]
            if following == start:
                break
            loop.append(following)
            vertex = following
        corners = np.array(loop)
        turns = np.any(
            np.sign(corners - np.roll(corners, 1, axis=0))
            != np.sign(np.roll(corners, -1, axis=0) - corners),
            axis=1,
        )
        corners = corners[turns]
        xs.append(np.append(x_edges[corners[:, 0]], np.nan))
        ys.append(np.append(y_edges[corners[:, 1]], np.nan))
    return np.concatenate(xs), np.concatenate(ys)


def _overlay_traces(
    overlay: Overlay,
    x: np.ndarray,
    y: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> list[go.Heatmap | go.Scatter | go.Contour]:
    tint = go.Heatmap(
        z=np.where(overlay.mask, 1.0, np.nan),
        x=x,
        y=y,
        colorscale=[[0.0, overlay.color], [1.0, overlay.color]],
        showscale=False,
        opacity=overlay.alpha,
        hoverinfo="skip",
        showlegend=False,
        name=overlay.label,
    )
    outline = go.Contour(
        z=overlay.mask.astype(np.float64),
        x=x,
        y=y,
        contours=dict(
            start=MASK_LEVEL, end=MASK_LEVEL, size=1, coloring="lines", showlabels=False
        ),
        colorscale=[[0.0, overlay.color], [1.0, overlay.color]],
        line=dict(color=overlay.color, width=OVERLAY_OUTLINE_PX, smoothing=0),
        showscale=False,
        hoverinfo="skip",
        showlegend=False,
    )
    if not overlay.hatch:
        return [tint, outline]
    polygons_x, polygons_y = _mask_polygons(overlay.mask, x_edges, y_edges)
    hatch = go.Scatter(
        x=polygons_x,
        y=polygons_y,
        mode="lines",
        line=dict(width=0, color=overlay.color),
        fill="toself",
        fillpattern=hatch_pattern(overlay.hatch, overlay.color),
        hoverinfo="skip",
        showlegend=False,
        name=overlay.label,
    )
    return [tint, hatch, outline]


def _legend_trace(entry: LegendEntry) -> go.Scatter:
    """An empty trace that only lists ``entry`` in the legend."""
    if entry.kind == "patch" and entry.hatch:
        style = dict(
            mode="lines",
            line=dict(width=0, color=entry.color),
            fill="toself",
            fillpattern=hatch_pattern(entry.hatch, entry.color),
        )
    elif entry.kind == "patch":
        style = dict(
            mode="markers",
            marker=dict(
                symbol="square",
                size=LEGEND_MARKER_PX,
                color=entry.color,
                opacity=LEGEND_PATCH_ALPHA,
                line=dict(color=entry.color, width=1),
            ),
        )
    else:
        style = dict(
            mode="lines",
            line=dict(color=entry.color, dash=entry.dash),
            opacity=entry.alpha,
        )
    return go.Scatter(
        x=[None], y=[None], name=entry.label, showlegend=True, hoverinfo="skip", **style
    )


def _symlog_ticks(
    low: float, high: float, linthresh: float
) -> tuple[list[float], list[str]]:
    """Axis positions and labels of zero and the powers of ten in ``[low, high]``."""
    top = max(abs(low), abs(high))
    first = int(np.floor(np.log10(linthresh)))
    powers = 10.0 ** np.arange(first, int(np.ceil(np.log10(top))) + 1)
    values = np.array(sorted({0.0, *powers, *-powers}))
    values = values[(values >= low) & (values <= high)]
    return list(symlog(values, linthresh)), [f"{v:g}" for v in values]


def _line_positions(values: np.ndarray, panel: LinePanel) -> np.ndarray:
    """Where ``values`` sit on the y axis of ``panel``, symlog-transformed if needed."""
    if panel.y_scale == "symlog":
        return symlog(values, panel.y_linthresh)
    return values


def _line_x_axis(panel: LinePanel) -> dict[str, object]:
    low, high = float(panel.x[0]), float(panel.x[-1])
    if panel.x_scale == "log":
        return {"type": "log", "range": [np.log10(low), np.log10(high)]}
    return {"type": "linear", "range": [low, high]}


def _line_axis(panel: LinePanel) -> dict[str, object]:
    low, high = panel.y_lim
    match panel.y_scale:
        case "linear":
            return {"type": "linear", "range": [low, high]}
        case "log":
            return {"type": "log", "range": [np.log10(low), np.log10(high)]}
        case "symlog":
            positions = symlog(np.array([low, high]), panel.y_linthresh)
            tickvals, ticktext = _symlog_ticks(low, high, panel.y_linthresh)
            return {
                "type": "linear",
                "range": list(positions),
                "tickmode": "array",
                "tickvals": tickvals,
                "ticktext": ticktext,
            }


def _owned(figure: PlotFigure) -> go.Figure:
    if not isinstance(figure, go.Figure):
        raise TypeError(f"not a plotly figure: {type(figure).__name__}")
    return figure


@dataclass
class _KaleidoBrowser:
    """
    The one browser Kaleido keeps for a :meth:`PlotlyBackend.session`.

    The Kaleido server is a process-wide singleton, and so is this class. ``depth``
    counts the open sessions. ``running`` says whether the first save has started the
    server. Without a session every ``write_image`` starts and stops its own browser,
    which takes about a second.
    """

    depth: int = 0
    running: bool = False

    def start_if_held(self) -> None:
        if self.depth and not self.running:
            kaleido.start_sync_server(
                silence_warnings=True, headers=pio.defaults.headers
            )
            self.running = True

    @contextmanager
    def hold(self) -> Generator[None]:
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if not self.depth and self.running:
                self.running = False
                kaleido.stop_sync_server(silence_warnings=True)


_BROWSER = _KaleidoBrowser()


class PlotlyBackend:
    """
    The backend whose figures are :class:`plotly.graph_objects.Figure` objects.

    Args:
        output: Format and resolution of the files the backend saves.
    """

    def __init__(self, output: FigureOutputConfig = FigureOutputConfig()) -> None:
        self.output = output

    def render(self, spec: FigureSpec) -> go.Figure:
        """
        Draw a spec as a Plotly figure, without a browser.

        The figure has the size of the spec. The margins follow
        :func:`~neurde.viz.figures.layout.margins`. The figure is at least
        ``TITLE_CHAR_PX`` pixels wide for each character of the title.

        Args:
            spec: The figure to draw.

        Returns:
            The figure.
        """
        n_rows, n_cols = len(spec.grid), len(spec.grid[0])
        width, height = (round(v * PX_PER_INCH) for v in spec.size)
        width = max(width, TITLE_CHAR_PX * len(spec.title))
        room = margins(
            spec.grid,
            title=bool(spec.title),
            subtitle=bool(spec.subtitle),
            legend=bool(spec.legend),
            shared_axes=spec.shared_axes,
            shared_colorbar=spec.colorbar_label is not None,
        )
        margin = dict(
            l=round(room.left * PX_PER_INCH),
            r=round(room.right * PX_PER_INCH),
            t=round(room.top * PX_PER_INCH),
            b=round(room.bottom * PX_PER_INCH),
        )
        plot_width = width - margin["l"] - margin["r"]
        plot_px = (plot_width, height - margin["t"] - margin["b"])
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            horizontal_spacing=min(
                room.gap_h * PX_PER_INCH / plot_width, 0.9 / max(n_cols - 1, 1)
            ),
            vertical_spacing=min(
                room.gap_v * PX_PER_INCH / plot_px[1], 0.9 / max(n_rows - 1, 1)
            ),
        )
        shared_bar = spec.colorbar_label
        for r, row in enumerate(spec.grid):
            for c, panel in enumerate(row):
                if panel is None:
                    continue
                self._draw_panel(
                    fig,
                    panel,
                    row=r + 1,
                    col=c + 1,
                    n_cols=n_cols,
                    plot_px=plot_px,
                    shared_bar=shared_bar,
                )
                if isinstance(panel, HeatmapPanel):
                    shared_bar = None
                if not spec.shared_axes:
                    continue
                if any(spec.grid[rr][c] is not None for rr in range(r + 1, n_rows)):
                    fig.update_xaxes(showticklabels=False, row=r + 1, col=c + 1)
                if any(spec.grid[r][cc] is not None for cc in range(c)):
                    fig.update_yaxes(showticklabels=False, row=r + 1, col=c + 1)
        if spec.subtitle:
            fig.add_annotation(
                text=_text(spec.subtitle),
                xref="paper",
                yref="paper",
                x=0.5,
                y=1.0,
                yanchor="bottom",
                yshift=SUBTITLE_PX - 2,
                showarrow=False,
                font=dict(size=SUBTITLE_FONT_PX),
                name="subtitle",
            )
        for entry in spec.legend:
            fig.add_trace(_legend_trace(entry))
        legend_offset_px = (room.right - LEGEND_IN) * PX_PER_INCH - LEGEND_CLEARANCE_PX
        legend_x = 1.0 + legend_offset_px / plot_width
        fig.update_layout(
            title=dict(
                text=_text(spec.title),
                x=0.5,
                xanchor="center",
                y=1.0,
                yanchor="top",
                yref="container",
                pad=dict(t=12),
                font=dict(size=TITLE_PX),
            )
            if spec.title
            else None,
            width=width,
            height=height,
            margin=margin,
            legend=dict(
                x=legend_x,
                y=0.0,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0)",
                itemsizing="constant",
            ),
        )
        return fig

    @staticmethod
    def _draw_panel(
        fig: go.Figure,
        panel: HeatmapPanel | LinePanel,
        *,
        row: int,
        col: int,
        n_cols: int,
        plot_px: tuple[float, float],
        shared_bar: str | None,
    ) -> None:
        x_id, y_id = _axis_names(row, col, n_cols)
        x_domain = fig.layout[f"xaxis{x_id[1:]}"].domain
        y_domain = fig.layout[f"yaxis{y_id[1:]}"].domain
        if isinstance(panel, HeatmapPanel) and panel.aspect == "equal":
            x_domain, y_domain = _square_domains(panel, x_domain, y_domain, plot_px)
            fig.update_xaxes(domain=x_domain, row=row, col=col)
            fig.update_yaxes(domain=y_domain, row=row, col=col)
        if panel.title:
            fig.add_annotation(
                text=_text(panel.title),
                xref=f"{x_id} domain",
                yref=f"{y_id} domain",
                x=0.5,
                y=1.0,
                yanchor="bottom",
                showarrow=False,
                font=dict(size=PANEL_TITLE_FONT_PX),
                name="title",
            )
        if isinstance(panel, HeatmapPanel) and panel.caption:
            fig.add_annotation(
                text=_text(panel.caption),
                xref=f"{x_id} domain",
                yref=f"{y_id} domain",
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="top",
                showarrow=False,
                font=dict(size=CAPTION_FONT_PX),
                bgcolor="rgba(255,255,255,0.65)",
                name="caption",
            )
        match panel:
            case HeatmapPanel():
                x, y = _centres(panel.x_edges), _centres(panel.y_edges)
                scale = panel.scale
                if panel.colorbar:
                    bar = dict(
                        x=x_domain[1],
                        xanchor="left",
                        xpad=COLORBAR_PAD_PX,
                        y=0.5 * (y_domain[0] + y_domain[1]),
                        yanchor="middle",
                        len=y_domain[1] - y_domain[0],
                        thickness=COLORBAR_THICKNESS_PX,
                        title=dict(
                            text=_text(panel.colorbar_label) or None, side="right"
                        ),
                    )
                elif shared_bar is not None:
                    bar = dict(
                        x=1.0,
                        xanchor="left",
                        xpad=COLORBAR_PAD_PX,
                        y=0.5,
                        yanchor="middle",
                        len=0.9,
                        thickness=COLORBAR_THICKNESS_PX,
                        title=dict(text=_text(shared_bar) or None, side="right"),
                    )
                else:
                    bar = None
                fig.add_trace(
                    go.Heatmap(
                        z=panel.values,
                        x=x,
                        y=y,
                        colorscale=_colorscale(scale.cmap),
                        zmin=scale.vmin,
                        zmax=scale.vmax,
                        showscale=bar is not None,
                        meta=scale.cmap,
                        colorbar=bar,
                    ),
                    row=row,
                    col=col,
                )
                for overlay in panel.overlays:
                    for trace in _overlay_traces(
                        overlay, x, y, panel.x_edges, panel.y_edges
                    ):
                        fig.add_trace(trace, row=row, col=col)
                fig.update_xaxes(
                    range=list(panel.x_range),
                    title_text=_text(panel.xlabel) or None,
                    row=row,
                    col=col,
                )
                fig.update_yaxes(
                    range=list(panel.y_range),
                    title_text=_text(panel.ylabel) or None,
                    row=row,
                    col=col,
                )
            case LinePanel():
                for series in panel.series:
                    fig.add_trace(
                        go.Scatter(
                            x=panel.x,
                            y=_line_positions(series.values, panel),
                            customdata=(
                                series.values if panel.y_scale == "symlog" else None
                            ),
                            meta=(
                                panel.y_linthresh if panel.y_scale == "symlog" else None
                            ),
                            mode="lines",
                            name=series.label,
                            line=dict(
                                color=series.color,
                                dash=series.dash,
                                width=series.width * PX_PER_INCH / POINTS_PER_INCH,
                            ),
                            opacity=series.alpha,
                            showlegend=False,
                        ),
                        row=row,
                        col=col,
                    )
                fig.update_xaxes(
                    **_line_x_axis(panel),
                    title_text=_text(panel.xlabel) or None,
                    row=row,
                    col=col,
                )
                fig.update_yaxes(
                    **_line_axis(panel),
                    title_text=_text(panel.ylabel) or None,
                    row=row,
                    col=col,
                )

    def save(self, figure: PlotFigure, path: PathLike) -> None:
        """
        Write a figure to a static image file through Kaleido.

        The suffix of ``path`` sets the format. A raster format has the scale
        ``output.dpi / PX_PER_INCH`` (:data:`~neurde.viz.figures.layout.PX_PER_INCH`). A
        vector format has the scale 1. Every image starts a browser unless a
        :meth:`session` keeps one running. A figure of another backend raises
        ``TypeError``.

        Args:
            figure: A figure that this backend rendered.
            path: Destination file.

        Raises:
            RuntimeError: If Kaleido or its browser fails. The message names the fix.
        """
        plotly_figure = _owned(figure)
        target = as_path(path)
        scale = (
            1.0
            if target.suffix.removeprefix(".") in VECTOR_FIGURE_FORMATS
            else self.output.dpi / PX_PER_INCH
        )
        try:
            ensure_kaleido()
            _BROWSER.start_if_held()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=KOPTS_WARNING)
                plotly_figure.write_image(str(target), scale=scale)
        # Kaleido and its browser raise different errors per version: re-raised with the fix.
        except Exception as e:
            raise RuntimeError(
                "Plotly could not write a static image (Kaleido export). "
                "Select plots.backend=matplotlib, or align Plotly and Kaleido "
                "versions (e.g. Plotly >= 6.1 with Kaleido 1.x, or Plotly 5.x with "
                "kaleido 0.2.x). "
                "See https://plotly.com/python/static-image-export/"
            ) from e

    def session(self) -> AbstractContextManager[None]:
        """
        Return a context manager that keeps one Kaleido browser running.

        A loop that saves many figures starts the browser once. The browser starts at
        the first save in the block and stops when the last open block exits. The
        context is re-entrant.

        Returns:
            The context manager.
        """
        return _BROWSER.hold()

    def close(self, figure: PlotFigure) -> None:
        """
        Check that a figure belongs to this backend.

        Plotly holds nothing to release. A figure of another backend raises
        ``TypeError``.

        Args:
            figure: A figure that this backend rendered.
        """
        _owned(figure)
