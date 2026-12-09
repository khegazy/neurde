# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Matplotlib backend: a spec is drawn as imshow heatmaps and line axes on one grid.

``MatplotlibBackend`` draws every element of a spec on a constrained-layout figure.
Heatmaps use ``imshow`` with the lower origin, and boundary layers are a tint, a hatch
and an outline.

``get_backend`` imports it on request. Importing it selects the Agg canvas, so it stays
apart from the code that needs no matplotlib figure.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from neurde.config.components.plots import FigureOutputConfig
from neurde.utils.fs import PathLike, as_path
from neurde.viz.figures.backends.base import PlotFigure
from neurde.viz.figures.spec import (
    LEGEND_PATCH_ALPHA,
    MASK_LEVEL,
    SYMLOG_LINSCALE,
    Dash,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Overlay,
)

type LegendHandle = Patch | Line2D

_LINESTYLES: dict[Dash, Literal["-", "--", ":"]] = {
    "solid": "-",
    "dash": "--",
    "dot": ":",
}


def _overlay_patch(color: str, hatch: str | None, label: str) -> Patch:
    return Patch(
        facecolor=to_rgba(color, alpha=LEGEND_PATCH_ALPHA),
        edgecolor=color,
        hatch=hatch or "",
        label=label,
    )


def _draw_overlays(
    ax: Axes,
    overlays: Sequence[Overlay],
    *,
    extent: tuple[float, float, float, float],
    aspect: Literal["equal", "auto"],
) -> None:
    """Tint, hatch and outline the boundary-layer masks over the heatmap on ``ax``."""
    for layer in overlays:
        ny, nx = layer.mask.shape
        rgba = np.zeros((ny, nx, 4), dtype=np.float64)
        rgba[layer.mask] = to_rgba(layer.color, alpha=layer.alpha)
        ax.imshow(
            rgba,
            origin="lower",
            extent=extent,
            aspect=aspect,
            interpolation="nearest",
            zorder=3,
        )
        if layer.hatch:
            masked = np.ma.masked_where(
                ~layer.mask, np.ones((ny, nx), dtype=np.float64)
            )
            with plt.rc_context({"hatch.color": layer.color, "hatch.linewidth": 0.85}):
                ax.contourf(
                    masked,
                    levels=[MASK_LEVEL, MASK_LEVEL + 1.0],
                    colors=["none"],
                    hatches=[layer.hatch],
                    extent=extent,
                    origin="lower",
                    zorder=4,
                )
        ax.contour(
            layer.mask.astype(np.float64),
            levels=[MASK_LEVEL],
            colors=(layer.color,),
            linewidths=0.7,
            origin="lower",
            extent=extent,
            zorder=5,
        )


def _legend_handle(entry: LegendEntry) -> LegendHandle:
    if entry.kind == "patch":
        return _overlay_patch(entry.color, entry.hatch, entry.label)
    return Line2D(
        [],
        [],
        color=entry.color,
        alpha=entry.alpha,
        linestyle=_LINESTYLES[entry.dash],
        label=entry.label,
    )


def _draw_heatmap(fig: Figure, ax: Axes, panel: HeatmapPanel) -> AxesImage:
    extent = (
        float(panel.x_edges[0]),
        float(panel.x_edges[-1]),
        float(panel.y_edges[0]),
        float(panel.y_edges[-1]),
    )
    scale = panel.scale
    image = ax.imshow(
        panel.values,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        aspect=panel.aspect,
        cmap=scale.cmap,
        vmin=scale.vmin,
        vmax=scale.vmax,
    )
    _draw_overlays(ax, panel.overlays, extent=extent, aspect=panel.aspect)
    if panel.colorbar:
        cax = ax.inset_axes((1.03, 0.0, 0.05, 1.0))
        fig.colorbar(image, cax=cax, label=panel.colorbar_label)
    ax.set_xlim(*panel.x_range)
    ax.set_ylim(*panel.y_range)
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)
    if panel.caption:
        ax.text(
            0.02,
            0.98,
            panel.caption,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            color="0.15",
            bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 1.5},
        )
    return image


def _draw_lines(ax: Axes, panel: LinePanel) -> None:
    for series in panel.series:
        ax.plot(
            panel.x,
            series.values,
            color=series.color,
            alpha=series.alpha,
            label=series.label,
            linestyle=_LINESTYLES[series.dash],
            linewidth=series.width,
        )
    ax.set_xscale(panel.x_scale)
    if panel.y_scale == "symlog":
        ax.set_yscale("symlog", linthresh=panel.y_linthresh, linscale=SYMLOG_LINSCALE)
    else:
        ax.set_yscale(panel.y_scale)
    ax.set_ylim(*panel.y_lim)
    ax.set_xlim(float(panel.x[0]), float(panel.x[-1]))
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)


def _owned(figure: PlotFigure) -> Figure:
    if not isinstance(figure, Figure):
        raise TypeError(f"not a matplotlib figure: {type(figure).__name__}")
    return figure


class MatplotlibBackend:
    """
    The backend whose figures are matplotlib ``Figure`` objects on the Agg canvas.

    Args:
        output: Format and resolution of the files the backend saves.
    """

    def __init__(self, output: FigureOutputConfig = FigureOutputConfig()) -> None:
        self.output = output

    def render(self, spec: FigureSpec) -> Figure:
        """
        Draw a spec as a matplotlib figure.

        Args:
            spec: The figure to draw.

        Returns:
            The figure. It uses constrained layout and the size of the spec.
        """
        n_rows, n_cols = len(spec.grid), len(spec.grid[0])
        fig = plt.figure(figsize=spec.size, layout="constrained")
        grid = fig.add_gridspec(n_rows, n_cols)
        axes: list[Axes] = []
        first_image: AxesImage | None = None
        for r, row in enumerate(spec.grid):
            for c, panel in enumerate(row):
                if panel is None:
                    continue
                ax = fig.add_subplot(grid[r, c])
                axes.append(ax)
                ax.set_title(panel.title, fontsize=11)
                match panel:
                    case HeatmapPanel():
                        image = _draw_heatmap(fig, ax, panel)
                        first_image = first_image or image
                    case LinePanel():
                        _draw_lines(ax, panel)
                if spec.shared_axes:
                    if any(spec.grid[rr][c] is not None for rr in range(r + 1, n_rows)):
                        ax.xaxis.set_visible(False)
                    if any(spec.grid[r][cc] is not None for cc in range(c)):
                        ax.yaxis.set_visible(False)
        if spec.colorbar_label is not None and first_image is not None:
            fig.colorbar(
                first_image,
                ax=axes,
                location="right",
                shrink=0.9,
                label=spec.colorbar_label,
            )
        if spec.legend:
            fig.legend(
                handles=[_legend_handle(entry) for entry in spec.legend],
                loc="outside right upper",
                frameon=False,
                fontsize=8,
            )
        if spec.title or spec.subtitle:
            fig.suptitle(
                "\n".join(t for t in (spec.title, spec.subtitle) if t), fontsize=12
            )
        return fig

    def save(self, figure: PlotFigure, path: PathLike) -> None:
        """
        Write a figure to a file.

        The suffix of ``path`` sets the format. The resolution is ``output.dpi``, and
        the bounding box is tight. A figure of another backend raises ``TypeError``.

        Args:
            figure: A figure that this backend rendered.
            path: Destination file.
        """
        _owned(figure).savefig(as_path(path), dpi=self.output.dpi, bbox_inches="tight")

    def session(self) -> AbstractContextManager[None]:
        """
        Return a context manager that holds nothing.

        Matplotlib needs no setup to save many figures.

        Returns:
            A context manager that does nothing.
        """
        return nullcontext()

    def close(self, figure: PlotFigure) -> None:
        """
        Close a figure and release its memory.

        A figure of another backend raises ``TypeError``.

        Args:
            figure: A figure that this backend rendered.
        """
        plt.close(_owned(figure))
