# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the matplotlib backend draws from a spec: `neurde/viz/figures/backends/matplotlib.py`.

The figure is read back through its axes, images and lines. The array reaches the screen
as given: first axis vertical and increasing upward (pixels are in
`tests/viz/figures/test_pixels.py`). Spec elements are shared with the Plotly
backend, whose figures are compared in `test_parity.py`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle, BoundaryOverlay
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.viz.figures.backends.base import get_backend, save_figure
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.scale import symlog
from neurde.viz.figures.spec import (
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Overlay,
    Series,
)
from tests.support.figures import Render, legend_labels

NY, NX = 3, 4
SLAB = np.arange(NY * NX, dtype=np.float64).reshape(NY, NX) ** 2

SURFACE = BoundaryOverlay(
    mask=torch.tensor([[True] * NX, [False] * NX, [False] * NX]),
    style=StationaryNoSlip.DISPLAY,
    kind="surface",
)
INTERIOR = BoundaryOverlay(
    mask=torch.tensor(
        [[False] * NX, [False, True, True, False], [False, True, True, False]]
    ),
    style=BoundaryDisplayStyle(
        key="fixed_equilibrium",
        label="fixed eq. interior",
        color="#B279A2",
        hatch="..",
        fill_interior=True,
    ),
    kind="interior",
)


def drawn(render: Render, spec: FigureSpec) -> Figure:
    fig = render("matplotlib", spec)
    assert isinstance(fig, Figure)
    return fig


def a_pair(channels: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.standard_normal((channels, 3, 4)), rng.standard_normal((channels, 3, 4))


# --- a heatmap -----------------------------------------------------------------------


def test_a_heatmap_is_one_imshow_of_the_slab_with_a_colorbar_and_a_title(
    render: Render,
) -> None:
    fig = drawn(render, heatmap_figure(SLAB, title="iters"))

    ax = fig.axes[0]
    (im,) = ax.images
    np.testing.assert_array_equal(im.get_array(), SLAB)
    assert im.origin == "lower"
    assert im.get_cmap().name == "viridis"
    assert im.get_clim() == (SLAB.min(), SLAB.max())
    assert ax.get_aspect() == 1.0
    assert ax.get_title() == "iters"
    assert im.colorbar is not None


def test_overlays_are_tinted_layers_over_the_slab(render: Render) -> None:
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE, INTERIOR]))

    slab, surface_tint, interior_tint = fig.axes[0].images
    surface_rgba = np.asarray(surface_tint.get_array())
    interior_rgba = np.asarray(interior_tint.get_array())
    np.testing.assert_array_equal(np.asarray(slab.get_array()), SLAB)
    assert surface_rgba.shape == (NY, NX, 4)
    np.testing.assert_allclose(
        surface_rgba[0], [to_rgba(StationaryNoSlip.DISPLAY.color, alpha=0.40)] * NX
    )
    assert not surface_rgba[1:].any()
    np.testing.assert_allclose(interior_rgba[1, 1], to_rgba("#B279A2", alpha=0.28))
    assert not interior_rgba[0].any()


def test_the_overlay_legend_lists_each_style_once_with_its_hatch(
    render: Render,
) -> None:
    second = BoundaryOverlay(
        mask=torch.tensor([[False] * NX, [False] * NX, [True] * NX]),
        style=StationaryNoSlip.DISPLAY,
        kind="surface",
    )
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE, second, INTERIOR]))

    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        StationaryNoSlip.DISPLAY.label,
        "fixed eq. interior",
    ]
    assert legend.get_patches()[-1].get_hatch() == ".."
    assert len(fig.axes[0].images) == 4


# --- a grid of panels ----------------------------------------------------------------


def test_each_heatmap_of_a_pair_grid_has_its_own_colorbar_and_row_labels(
    render: Render,
) -> None:
    pred, target = a_pair(channels=2)
    fig = drawn(render, comparison_figure([pred, target], "lb", ComparisonOptions()))

    images = [im for ax in fig.axes for im in ax.images]
    assert len(images) == 6
    assert all(im.colorbar is not None for im in images)
    assert {ax.get_ylabel() for ax in fig.axes} >= {
        "Prediction",
        "Target",
        "Difference",
    }


def test_only_the_outer_edges_of_a_grid_carry_tick_labels(render: Render) -> None:
    pred, target = a_pair(channels=2)
    fig = drawn(render, comparison_figure([pred, target], "lb", ComparisonOptions()))

    grid: dict[tuple[int, int], plt.Axes] = {}
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if spec is not None and ax.images:
            grid[spec.rowspan.start, spec.colspan.start] = ax
    assert [grid[r, 0].xaxis.get_visible() for r in range(3)] == [False, False, True]
    assert [grid[0, c].yaxis.get_visible() for c in range(2)] == [True, False]


def test_a_figure_title_heads_the_grid(render: Render) -> None:
    spec = heatmap_figure(SLAB)
    titled = FigureSpec(grid=spec.grid, size=spec.size, title="the title")

    assert drawn(render, titled).get_suptitle() == "the title"


# --- lines ---------------------------------------------------------------------------


def test_a_line_panel_plots_its_series_on_its_y_range_and_scale(render: Render) -> None:
    x = np.arange(5.0)
    panel = LinePanel(
        title="p",
        x=x,
        series=(
            Series("a", x + 1.0, "blue", 1.0),
            Series("b", 2.0 * x + 1.0, "black", 0.5),
        ),
        y_lim=(0.5, 20.0),
        y_scale="log",
    )
    spec = FigureSpec(
        grid=((panel,),),
        size=(4.0, 3.0),
        legend=(
            LegendEntry("a", "blue", "line"),
            LegendEntry("b", "black", "line", 0.5),
        ),
    )

    fig = drawn(render, spec)

    (ax,) = fig.axes
    first, second = ax.lines
    np.testing.assert_array_equal(first.get_ydata(), x + 1.0)
    assert (second.get_label(), second.get_color(), second.get_alpha()) == (
        "b",
        "black",
        0.5,
    )
    assert ax.get_yscale() == "log"
    assert ax.get_ylim() == (0.5, 20.0)
    assert ax.get_xlim() == (0.0, 4.0)
    assert ax.get_title() == "p"
    assert legend_labels(fig) == ["a", "b"]


def test_an_empty_grid_cell_draws_nothing(render: Render) -> None:
    spec = heatmap_figure(SLAB)
    (panel,) = spec.grid[0]
    gapped = FigureSpec(grid=((panel, None),), size=spec.size)

    fig = drawn(render, gapped)

    assert len([ax for ax in fig.axes if ax.images]) == 1


A_LINE = LinePanel(
    "p",
    np.arange(1.0, 6.0),
    (Series("a", np.arange(1.0, 6.0) ** 3, "blue"),),
    (0.5, 200.0),
)
A_HEATMAP = HeatmapPanel(
    "h",
    np.arange(6.0).reshape(2, 3),
    np.arange(4.0),
    np.arange(3.0) * 2.0,
    ColorScale("viridis", 0.0, 5.0),
)


def test_a_symlog_line_panel_draws_a_symlog_axis_with_its_threshold(
    render: Render,
) -> None:
    panel = replace(A_LINE, y_scale="symlog", y_linthresh=2.0, y_lim=(-1.0, 200.0))

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0)))

    (ax,) = fig.axes
    assert ax.get_yscale() == "symlog"
    probe = np.array([-3.0, 0.5, 2.0, 50.0])
    np.testing.assert_allclose(
        ax.yaxis.get_transform().transform(probe), symlog(probe, 2.0)
    )
    assert ax.get_ylim() == (-1.0, 200.0)


def test_a_series_is_drawn_in_its_dash_and_width_and_a_legend_row_in_its_dash(
    render: Render,
) -> None:
    x = np.arange(1.0, 6.0)
    panel = LinePanel(
        title="p",
        x=x,
        series=(
            Series("a", x, "blue"),
            Series("b", x, "black", dash="dash", width=3.0),
            Series("c", x, "red", dash="dot"),
        ),
        y_lim=(0.0, 6.0),
        x_scale="log",
    )
    spec = FigureSpec(
        grid=((panel,),),
        size=(4.0, 3.0),
        legend=(LegendEntry("b", "black", "line", dash="dash"),),
    )

    fig = drawn(render, spec)

    (ax,) = fig.axes
    assert [line.get_linestyle() for line in ax.lines] == ["-", "--", ":"]
    assert [line.get_linewidth() for line in ax.lines][1] == 3.0
    assert ax.get_xscale() == "log"
    assert ax.get_xlim() == (1.0, 5.0)
    (legend_line,) = fig.legends[0].get_lines()
    assert legend_line.get_linestyle() == "--"


def test_a_line_panel_carries_its_axis_labels(render: Render) -> None:
    panel = replace(A_LINE, xlabel="x", ylabel="$\\rho$")

    (ax,) = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0))).axes

    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "$\\rho$")


def test_a_heatmap_caption_is_a_note_in_its_upper_left_corner(render: Render) -> None:
    panel = replace(A_HEATMAP, caption="$r=0.50$")

    (ax,) = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0))).axes

    (note,) = ax.texts
    assert note.get_text() == "$r=0.50$"
    assert note.get_position() == (0.02, 0.98)
    assert note.get_transform() == ax.transAxes


@pytest.mark.parametrize("aspect", ["equal", "auto"])
def test_a_heatmap_has_the_aspect_and_view_it_asks_for(
    render: Render, aspect: str
) -> None:
    panel = replace(
        A_HEATMAP,
        aspect=cast("Literal['equal', 'auto']", aspect),
        x_lim=(0.5, 2.0),
        y_lim=(1.0, 3.0),
        colorbar=False,
    )

    (ax,) = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0))).axes

    assert ax.get_aspect() == (1.0 if aspect == "equal" else "auto")
    assert (ax.get_xlim(), ax.get_ylim()) == ((0.5, 2.0), (1.0, 3.0))


def test_overlays_keep_the_aspect_of_an_auto_panel(render: Render) -> None:
    panel = replace(
        A_HEATMAP,
        aspect="auto",
        overlays=(
            Overlay(
                np.ones((2, 3), dtype=bool), "wall", "wall", "#4C78A8", None, "surface"
            ),
        ),
    )

    (ax,) = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0))).axes

    assert ax.get_aspect() == "auto"


def test_a_shared_colourbar_is_one_for_all_panels_and_none_per_panel(
    render: Render,
) -> None:
    panel = replace(A_HEATMAP, colorbar=False)
    spec = FigureSpec(grid=((panel, panel),), size=(6.0, 3.0), colorbar_label="the bar")

    fig = drawn(render, spec)

    images = [im for ax in fig.axes for im in ax.images]
    bars = {id(im.colorbar): im.colorbar for im in images if im.colorbar is not None}
    assert len(images) == 2
    assert [bar.ax.get_ylabel() for bar in bars.values()] == ["the bar"]


def test_a_figure_without_shared_axes_keeps_every_tick_label(render: Render) -> None:
    panel = A_LINE
    grid = ((panel, panel), (panel, panel))

    shared = drawn(render, FigureSpec(grid=grid, size=(6.0, 5.0)))
    own = drawn(render, FigureSpec(grid=grid, size=(6.0, 5.0), shared_axes=False))

    assert [ax.xaxis.get_visible() for ax in shared.axes] == [False, False, True, True]
    assert [ax.yaxis.get_visible() for ax in shared.axes] == [True, False, True, False]
    assert all(ax.xaxis.get_visible() and ax.yaxis.get_visible() for ax in own.axes)


# --- files and ownership -------------------------------------------------------------


def test_a_figure_is_written_as_a_png(tmp_path: Path, render: Render) -> None:
    pred, target = a_pair(channels=1)
    backend = get_backend("matplotlib")
    fig = backend.render(comparison_figure([pred, target], "lb", ComparisonOptions()))
    try:
        backend.save(fig, tmp_path / "out.png")
    finally:
        backend.close(fig)

    assert (tmp_path / "out.png").read_bytes().startswith(b"\x89PNG")


def test_a_session_of_matplotlib_saves_what_it_always_did(tmp_path: Path) -> None:
    backend = get_backend("matplotlib")
    with backend.session(), backend.session():
        save_figure(backend, heatmap_figure(SLAB), tmp_path / "in.png")

    assert (tmp_path / "in.png").read_bytes().startswith(b"\x89PNG")


def test_closing_a_figure_releases_it() -> None:
    backend = get_backend("matplotlib")
    fig = backend.render(heatmap_figure(SLAB))
    assert plt.fignum_exists(fig.number)

    backend.close(fig)

    assert not plt.fignum_exists(fig.number)


def test_a_figure_of_another_backend_is_refused(tmp_path: Path) -> None:
    other = get_backend("plotly").render(heatmap_figure(SLAB))

    with pytest.raises(TypeError, match="not a matplotlib figure"):
        get_backend("matplotlib").save(other, tmp_path / "x.png")
