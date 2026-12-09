# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the Plotly backend draws from a spec: `neurde/viz/figures/backends/plotly.py`.

Figures are Plotly data until exported, so their traces and layout are read directly:
no browser is involved. Export goes through Kaleido and a headless browser, an external
system, and is tested in `test_plotly_export.py`. What the two backends show alike is in
`test_parity.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import pytest
import torch
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle, BoundaryOverlay
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.viz.figures.backends.plotly import (
    HATCH_TILE_PX,
    POINTS_PER_INCH,
    hatch_pattern,
)
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.layout import PX_PER_INCH
from neurde.viz.figures.scale import symlog
from neurde.viz.figures.spec import (
    SYMLOG_LINSCALE,
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Overlay,
    Series,
    unit_edges,
)
from tests.support.figures import Render, filled_cells, legend_labels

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


def drawn(render: Render, spec: FigureSpec) -> go.Figure:
    fig = render("plotly", spec)
    assert isinstance(fig, go.Figure)
    return fig


# --- a heatmap -----------------------------------------------------------------------


def test_a_heatmap_is_one_trace_of_the_slab_as_given_with_a_title(
    render: Render,
) -> None:
    fig = drawn(render, heatmap_figure(SLAB, title="iters"))

    (trace,) = fig.data
    assert isinstance(trace, go.Heatmap)
    np.testing.assert_array_equal(trace.z, SLAB)
    assert [a.text for a in fig.layout.annotations] == ["iters"]


def test_a_heatmap_cell_is_drawn_square(render: Render) -> None:
    pred = np.random.default_rng(0).standard_normal((1, 12, 5))
    fig = drawn(render, comparison_figure([pred], "lb", ComparisonOptions()))

    margin = fig.layout.margin
    plot_width = fig.layout.width - margin.l - margin.r
    plot_height = fig.layout.height - margin.t - margin.b
    x0, x1 = fig.layout.xaxis.domain
    y0, y1 = fig.layout.yaxis.domain
    assert ((x1 - x0) * plot_width) / ((y1 - y0) * plot_height) == pytest.approx(12 / 5)


def test_a_heatmap_is_coloured_between_the_limits_of_its_spec(render: Render) -> None:
    fig = drawn(render, heatmap_figure(SLAB))

    assert (fig.data[0].zmin, fig.data[0].zmax) == (SLAB.min(), SLAB.max())


def test_the_colour_scale_is_the_matplotlib_map_it_names(render: Render) -> None:
    fig = drawn(render, heatmap_figure(SLAB))

    scale = fig.data[0].colorscale
    for stop, colour in scale[::16]:
        assert to_rgba(colour) == pytest.approx(colormaps["viridis"](stop), abs=2e-3)


def test_every_heatmap_has_a_colorbar_beside_it(render: Render) -> None:
    pred = np.random.default_rng(0).standard_normal((2, 3, 4))
    fig = drawn(
        render, comparison_figure([pred, pred + 1.0], "lb", ComparisonOptions())
    )

    heatmaps = [t for t in fig.data if isinstance(t, go.Heatmap)]
    assert len(heatmaps) == 6
    assert all(t.showscale for t in heatmaps)
    assert len({(t.colorbar.x, t.colorbar.y) for t in heatmaps}) == 6


def test_overlays_are_a_tint_a_hatch_where_set_and_a_contour_per_layer(
    render: Render,
) -> None:
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE, INTERIOR]))

    assert [type(trace).__name__ for trace in fig.data[:6]] == [
        "Heatmap",
        "Heatmap",
        "Contour",
        "Heatmap",
        "Scatter",
        "Contour",
    ]
    _, surface_tint, surface_edge, interior_tint, _, _ = fig.data[:6]
    assert surface_tint.opacity == 0.40
    assert interior_tint.opacity == 0.28
    expected = np.full((NY, NX), np.nan)
    expected[0] = 1.0
    np.testing.assert_array_equal(surface_tint.z, expected)
    np.testing.assert_array_equal(surface_edge.z, SURFACE.mask.numpy().astype(float))


def filled(fig: go.Figure) -> list[go.Scatter]:
    """The polygon traces that are drawn on the panels, not listed in the legend."""
    return [
        t
        for t in fig.data
        if isinstance(t, go.Scatter) and t.fill == "toself" and not t.showlegend
    ]


def test_a_hatched_overlay_is_a_polygon_trace_filled_with_a_pattern(
    render: Render,
) -> None:
    fig = drawn(render, heatmap_figure(SLAB, overlays=[INTERIOR]))

    (hatch,) = filled(fig)
    assert hatch.fillpattern.shape == "."
    assert hatch.fillpattern.size == HATCH_TILE_PX / 2
    assert hatch.fillpattern.fgcolor == "#B279A2"
    assert hatch.fillpattern.bgcolor == "rgba(0,0,0,0)"


def test_an_overlay_without_a_hatch_draws_no_polygon_trace(render: Render) -> None:
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE]))

    assert filled(fig) == []


def a_panel_over(
    mask: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray
) -> FigureSpec:
    ny, nx = mask.shape
    overlay = Overlay(mask, "layer", "layer", "#D62728", "//", "surface")
    panel = HeatmapPanel(
        "p",
        np.zeros((ny, nx)),
        x_edges,
        y_edges,
        ColorScale("viridis", 0.0, 1.0),
        overlays=(overlay,),
    )
    return FigureSpec(grid=((panel,),), size=(4.0, 3.0))


def a_ring_with_an_island() -> np.ndarray:
    mask = np.zeros((9, 11), dtype=bool)
    mask[1:8, 1:10] = True
    mask[3:6, 3:8] = False
    mask[4, 5] = True
    return mask


def two_cells_touching_at_a_corner() -> np.ndarray:
    mask = np.zeros((4, 5), dtype=bool)
    mask[1, 1] = mask[2, 2] = True
    return mask


MASKS = [
    pytest.param(a_ring_with_an_island, id="ring-with-island"),
    pytest.param(two_cells_touching_at_a_corner, id="diagonal-neighbours"),
    pytest.param(lambda: np.ones((3, 4), dtype=bool), id="everything"),
    pytest.param(lambda: np.eye(5, dtype=bool)[::-1], id="anti-diagonal"),
    pytest.param(
        lambda: np.random.default_rng(3).random((12, 9)) > 0.45, id="scattered"
    ),
]


@pytest.mark.parametrize("make_mask", MASKS)
def test_the_hatch_polygons_cover_exactly_the_masked_cells(
    make_mask: Callable[[], np.ndarray], render: Render
) -> None:
    mask = make_mask()
    ny, nx = mask.shape
    x_edges = np.linspace(-1.0, 2.0, nx + 1)
    y_edges = np.linspace(5.0, 8.5, ny + 1) ** 2

    (hatch,) = filled(drawn(render, a_panel_over(mask, x_edges, y_edges)))

    np.testing.assert_array_equal(filled_cells(hatch, x_edges, y_edges), mask)
    corners = np.array(hatch.x, dtype=float)
    assert np.isin(corners[~np.isnan(corners)], x_edges).all()


def test_the_hatch_polygon_of_a_rectangle_has_its_four_corners(
    render: Render,
) -> None:
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 2:5] = True

    (hatch,) = filled(drawn(render, a_panel_over(mask, np.arange(7.0), np.arange(5.0))))

    assert sorted(zip(hatch.x[:4], hatch.y[:4])) == [(2, 1), (2, 3), (5, 1), (5, 3)]
    assert np.isnan(hatch.x[4]) and len(hatch.x) == 5


@pytest.mark.parametrize(
    ("hatch", "shape", "size"),
    [
        ("/", "/", HATCH_TILE_PX),
        ("//", "/", HATCH_TILE_PX / 2),
        ("\\\\", "\\", HATCH_TILE_PX / 2),
        ("x", "x", HATCH_TILE_PX),
        ("xxx", "x", HATCH_TILE_PX / 3),
        ("X", "x", HATCH_TILE_PX),
        ("-", "-", HATCH_TILE_PX),
        ("|", "|", HATCH_TILE_PX),
        ("+", "+", HATCH_TILE_PX),
        (".", ".", HATCH_TILE_PX),
        ("..", ".", HATCH_TILE_PX / 2),
        ("/\\", "x", HATCH_TILE_PX),
        ("-|", "+", HATCH_TILE_PX),
    ],
)
def test_a_matplotlib_hatch_is_the_plotly_pattern_of_its_shape_and_density(
    hatch: str, shape: str, size: float
) -> None:
    pattern = hatch_pattern(hatch, "#102030")

    assert (pattern["shape"], pattern["size"], pattern["fgcolor"]) == (
        shape,
        size,
        "#102030",
    )


def test_a_hatch_plotly_cannot_draw_is_drawn_as_slashes_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="cannot draw the hatch 'o'"):
        pattern = hatch_pattern("o", "red")

    assert pattern["shape"] == "/"


def test_the_legend_shows_a_hatched_style_with_its_pattern_and_the_others_as_a_patch(
    render: Render,
) -> None:
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE, INTERIOR]))

    plain, hatched = [t for t in fig.data if t.showlegend]
    assert plain.fill is None and plain.marker.symbol == "square"
    assert hatched.fill == "toself" and hatched.fillpattern.shape == "."


def test_the_overlay_legend_lists_each_style_once(render: Render) -> None:
    second = BoundaryOverlay(
        mask=torch.tensor([[False] * NX, [False] * NX, [True] * NX]),
        style=StationaryNoSlip.DISPLAY,
        kind="surface",
    )
    fig = drawn(render, heatmap_figure(SLAB, overlays=[SURFACE, second, INTERIOR]))

    assert legend_labels(fig) == [StationaryNoSlip.DISPLAY.label, "fixed eq. interior"]
    assert [t.showlegend for t in fig.data if isinstance(t, go.Heatmap)][1:] == [
        False,
        False,
        False,
    ]


# --- lines and gaps ------------------------------------------------------------------


def test_a_line_panel_on_a_log_axis_is_ranged_in_decades(render: Render) -> None:
    x = np.arange(1.0, 6.0)
    panel = LinePanel("p", x, (Series("a", x, "blue", 0.5),), (0.1, 100.0), "log")
    spec = FigureSpec(
        grid=((panel,),), size=(4.0, 3.0), legend=(LegendEntry("a", "blue", "line"),)
    )

    fig = drawn(render, spec)

    assert fig.layout.yaxis.type == "log"
    assert tuple(fig.layout.yaxis.range) == pytest.approx((-1.0, 2.0))
    assert fig.data[0].opacity == 0.5
    assert legend_labels(fig) == ["a"]


def test_a_series_is_drawn_in_its_dash_and_width_on_a_log_x_axis(
    render: Render,
) -> None:
    x = np.arange(1.0, 6.0)
    panel = LinePanel(
        "p",
        x,
        (Series("a", x, "blue", dash="dot", width=3.0), Series("b", x, "red")),
        (0.0, 6.0),
        x_scale="log",
    )
    spec = FigureSpec(
        grid=((panel,),),
        size=(4.0, 3.0),
        legend=(LegendEntry("a", "blue", "line", dash="dot"),),
    )

    fig = drawn(render, spec)

    assert fig.layout.xaxis.type == "log"
    assert tuple(fig.layout.xaxis.range) == pytest.approx((0.0, np.log10(5.0)))
    line, other, legend = fig.data
    assert (line.line.dash, other.line.dash, legend.line.dash) == (
        "dot",
        "solid",
        "dot",
    )
    assert line.line.width == pytest.approx(3.0 * PX_PER_INCH / POINTS_PER_INCH)


def test_an_empty_grid_cell_draws_no_trace(render: Render) -> None:
    spec = heatmap_figure(SLAB)
    (panel,) = spec.grid[0]
    gapped = FigureSpec(grid=((panel, None),), size=spec.size)

    fig = drawn(render, gapped)

    assert len(fig.data) == 1


def test_a_figure_title_heads_the_figure(render: Render) -> None:
    spec = heatmap_figure(SLAB)
    titled = FigureSpec(grid=spec.grid, size=spec.size, title="the title")

    assert drawn(render, titled).layout.title.text == "the title"


A_LINE = LinePanel(
    "p",
    np.arange(1.0, 6.0),
    (Series("a", np.array([-3.0, 0.0, 1e-3, 5.0, 4e3]), "blue"),),
    (-5.0, 5e3),
)
A_HEATMAP = HeatmapPanel(
    "h",
    np.arange(6.0).reshape(2, 3),
    np.arange(4.0),
    np.arange(3.0) * 2.0,
    ColorScale("viridis", 0.0, 5.0),
)


def test_a_symlog_line_panel_is_drawn_at_the_positions_of_a_matplotlib_symlog_axis(
    render: Render,
) -> None:
    panel = replace(A_LINE, y_scale="symlog", y_linthresh=1e-2)
    values = np.asarray(panel.series[0].values)
    mpl, ax = plt.subplots()
    try:
        ax.set_yscale("symlog", linthresh=1e-2, linscale=SYMLOG_LINSCALE)
        on_matplotlib = ax.yaxis.get_transform().transform(
            np.append(values, panel.y_lim)
        )
    finally:
        plt.close(mpl)

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0)))

    np.testing.assert_allclose(fig.data[0].y, on_matplotlib[:-2], rtol=1e-12)
    np.testing.assert_allclose(fig.layout.yaxis.range, on_matplotlib[-2:], rtol=1e-12)
    assert fig.layout.yaxis.type == "linear"
    np.testing.assert_array_equal(fig.data[0].customdata, values)


def test_a_symlog_axis_is_labelled_with_values_at_their_positions(
    render: Render,
) -> None:
    panel = replace(A_LINE, y_scale="symlog", y_linthresh=1e-2)

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0)))

    axis = fig.layout.yaxis
    assert list(axis.ticktext) == [
        "-1",
        "-0.1",
        "-0.01",
        "0",
        "0.01",
        "0.1",
        "1",
        "10",
        "100",
        "1000",
    ]
    np.testing.assert_allclose(
        axis.tickvals,
        symlog(np.array([float(t) for t in axis.ticktext]), 1e-2),
        rtol=1e-12,
    )


def test_a_line_panel_carries_its_axis_labels(render: Render) -> None:
    panel = replace(A_LINE, xlabel="x", ylabel="$p$")

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0)))

    assert (fig.layout.xaxis.title.text, fig.layout.yaxis.title.text) == ("x", "$p$")


def cell_pixels(fig: go.Figure) -> tuple[float, float]:
    margin = fig.layout.margin
    plot_width = fig.layout.width - margin.l - margin.r
    plot_height = fig.layout.height - margin.t - margin.b
    x0, x1 = fig.layout.xaxis.domain
    y0, y1 = fig.layout.yaxis.domain
    return (x1 - x0) * plot_width, (y1 - y0) * plot_height


def test_an_equal_heatmap_is_square_over_the_view_it_shows(render: Render) -> None:
    panel = replace(A_HEATMAP, x_lim=(0.0, 1.0), y_lim=(0.0, 4.0))

    width, height = cell_pixels(
        drawn(render, FigureSpec(grid=((panel,),), size=(6.0, 4.0)))
    )

    assert width / height == pytest.approx(1.0 / 4.0)


def test_a_heatmap_that_fills_its_cell_exactly_keeps_its_domain_inside_it(
    render: Render,
) -> None:
    """The aspect of this 30 x 20 panel is that of its cell: the centred domain
    computed from the pixel sizes came out as ``-1e-16`` and Plotly refused it."""
    panel = HeatmapPanel(
        "flat",
        np.zeros((20, 30)),
        unit_edges(30),
        unit_edges(20),
        ColorScale("viridis", 0.0, 1.0),
    )

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(6.0, 4.0)))

    edges = [*fig.layout.xaxis.domain, *fig.layout.yaxis.domain]
    assert min(edges) >= 0.0
    assert max(edges) <= 1.0


def test_an_auto_heatmap_fills_the_cell_that_an_equal_one_shrinks(
    render: Render,
) -> None:
    equal = replace(A_HEATMAP, aspect="equal")
    auto = replace(A_HEATMAP, aspect="auto")

    width_equal, height_equal = cell_pixels(
        drawn(render, FigureSpec(grid=((equal,),), size=(8.0, 4.0)))
    )
    width_auto, height_auto = cell_pixels(
        drawn(render, FigureSpec(grid=((auto,),), size=(8.0, 4.0)))
    )

    assert width_equal / height_equal == pytest.approx(3.0 / 4.0)
    assert width_auto > width_equal
    assert height_auto >= height_equal


def test_a_heatmap_caption_is_an_annotation_in_its_upper_left_corner(
    render: Render,
) -> None:
    panel = replace(A_HEATMAP, caption="$r=0.50$")

    fig = drawn(render, FigureSpec(grid=((panel,),), size=(4.0, 3.0)))

    (note,) = [a for a in fig.layout.annotations if a.name == "caption"]
    assert (note.text, note.x, note.y) == ("$r=0.50$", 0.02, 0.98)
    assert (note.xanchor, note.yanchor) == ("left", "top")


def test_a_shared_colourbar_is_one_trace_beside_the_whole_grid(render: Render) -> None:
    panel = replace(A_HEATMAP, colorbar=False)
    spec = FigureSpec(grid=((panel, panel),), size=(6.0, 3.0), colorbar_label="the bar")

    fig = drawn(render, spec)

    (bar,) = [t for t in fig.data if isinstance(t, go.Heatmap) and t.showscale]
    assert (bar.colorbar.title.text, bar.colorbar.x, bar.colorbar.len) == (
        "the bar",
        1.0,
        0.9,
    )
    assert len([t for t in fig.data if isinstance(t, go.Heatmap)]) == 2


def test_a_figure_without_shared_axes_keeps_every_tick_label(render: Render) -> None:
    grid = ((A_LINE, A_LINE), (A_LINE, A_LINE))

    shared = drawn(render, FigureSpec(grid=grid, size=(6.0, 5.0)))
    own = drawn(render, FigureSpec(grid=grid, size=(6.0, 5.0), shared_axes=False))

    def ticks(fig: go.Figure, letter: str) -> list[bool | None]:
        return [fig.layout[f"{letter}axis{n}"].showticklabels for n in ("", 2, 3, 4)]

    assert ticks(shared, "x") == [False, False, None, None]
    assert ticks(shared, "y") == [None, False, None, False]
    assert ticks(own, "x") == ticks(own, "y") == [None] * 4


def test_a_figure_is_at_least_as_wide_as_its_title(render: Render) -> None:
    long = "a title that is much longer than this narrow figure is wide " * 2
    spec = replace(heatmap_figure(SLAB), size=(2.0, 3.0), title=long)

    assert drawn(render, spec).layout.width >= 8 * len(long)


def test_columns_that_share_a_colourbar_sit_closer_than_columns_with_their_own(
    render: Render,
) -> None:
    own = replace(A_HEATMAP, aspect="auto")
    shared = replace(own, colorbar=False)

    def gap(spec: FigureSpec) -> float:
        fig = drawn(render, spec)
        margin = fig.layout.margin
        plot_width = fig.layout.width - margin.l - margin.r
        return (fig.layout.xaxis2.domain[0] - fig.layout.xaxis.domain[1]) * plot_width

    shared_gap = gap(
        FigureSpec(grid=((shared, shared),), size=(8.0, 3.0), colorbar_label="bar")
    )
    own_gap = gap(FigureSpec(grid=((own, own),), size=(8.0, 3.0)))

    assert shared_gap < own_gap


def test_a_subtitle_is_a_note_under_the_title(render: Render) -> None:
    spec = replace(heatmap_figure(SLAB), title="the title", subtitle="the subtitle")

    fig = drawn(render, spec)

    (note,) = [a for a in fig.layout.annotations if a.name == "subtitle"]
    assert (fig.layout.title.text, note.text) == ("the title", "the subtitle")


def test_text_around_math_is_wrapped_for_mathjax_and_a_pure_formula_is_not(
    render: Render,
) -> None:
    """MathJax typesets a whole string once it holds ``$...$``: unwrapped, the text
    around a formula would be lost."""
    mixed = replace(heatmap_figure(SLAB), title="nx=8 | $t_0$", subtitle="$u_x$")

    fig = drawn(render, mixed)

    assert fig.layout.title.text == r"$\text{nx=8 | }t_0$"
    (note,) = [a for a in fig.layout.annotations if a.name == "subtitle"]
    assert note.text == "$u_x$"
