# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The size of a static figure: `neurde/viz/figures/layout.py`.

One policy sizes every builder's figure: a panel keeps the aspect of its data (a line
panel is 4:3), the figure is the panels plus fixed margins. Both backends draw it, so the
plotting area each of them gives a panel is read back from the rendered figure (axes of
a drawn matplotlib figure, domains of a Plotly one), not from the policy's own numbers.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import plotly.graph_objects as go
import pytest
import torch
from matplotlib.figure import Figure
from neurde.config.components.plots import PlotRolloutStaticConfig
from neurde.viz.figures.backends.base import BackendName
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.correlation import correlation_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.build.snapshot import field_snapshot_figure
from neurde.viz.figures.layout import (
    LEGEND_IN,
    MAX_SIDE_IN,
    MIN_SIDE_IN,
    PANEL_IN,
    figure_size,
    margins,
    panel_aspect,
    panel_size,
    sized_figure,
)
from neurde.viz.figures.spec import (
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    unit_edges,
)
from neurde.viz.video import figure_rgba
from tests.support.figures import BACKENDS, Render, panel_boxes, panel_extent

DOMAINS = [
    pytest.param((512, 64), id="wide-512x64"),
    pytest.param((64, 512), id="tall-64x512"),
    pytest.param((64, 64), id="square-64x64"),
]
COVERAGE = 0.8
TOLERANCE = 0.01


def a_heatmap(nx: int, ny: int, *, title: str = "", colorbar: bool = True):
    return HeatmapPanel(
        title,
        np.zeros((ny, nx)),
        unit_edges(nx),
        unit_edges(ny),
        ColorScale("viridis", 0.0, 1.0),
        colorbar=colorbar,
    )


def pair_figure(nx: int, ny: int) -> FigureSpec:
    rng = np.random.default_rng(0)
    return comparison_figure(
        [rng.random((1, nx, ny)), rng.random((1, nx, ny))],
        "density",
        ComparisonOptions(),
    )


def lone_figure(nx: int, ny: int) -> FigureSpec:
    return comparison_figure(
        [np.random.default_rng(0).random((1, nx, ny))], "density", ComparisonOptions()
    )


def scalar_figure(nx: int, ny: int) -> FigureSpec:
    return heatmap_figure(np.zeros((ny, nx)), title="iterations")


def snapshot_result(nx: int, ny: int) -> dict[str, object]:
    return {
        "x": torch.arange(nx, dtype=torch.float64),
        "y": torch.arange(ny, dtype=torch.float64),
        "t": 0.5,
        "group": "toy",
        "density": torch.ones(ny, nx),
        "pressure": torch.ones(ny, nx),
    }


def snapshot_figure(nx: int, ny: int) -> FigureSpec:
    return field_snapshot_figure(
        snapshot_result(nx, ny), PlotRolloutStaticConfig(aspect="equal")
    )


def correlation_grid_figure(nx: int, ny: int) -> FigureSpec:
    pairs = [(0, 1, np.zeros((ny, nx))), (0, 2, np.zeros((ny, nx)))]
    return correlation_figure(pairs, channel_labels=["a", "b", "c"], title="corr")


BUILDERS: list[Callable[[int, int], FigureSpec]] = [
    pair_figure,
    lone_figure,
    scalar_figure,
    snapshot_figure,
    correlation_grid_figure,
]
BUILDER_IDS = ["pair", "lone", "scalar", "snapshot", "correlation"]


# --- the aspect of a panel is the aspect of its data, on both backends ----------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("builder", BUILDERS, ids=BUILDER_IDS)
@pytest.mark.parametrize("domain", DOMAINS)
def test_every_figure_draws_a_panel_at_the_aspect_of_its_domain(
    render: Render,
    backend: BackendName,
    builder: Callable[[int, int], FigureSpec],
    domain: tuple[int, int],
) -> None:
    nx, ny = domain

    boxes = panel_boxes(render(backend, builder(nx, ny)))

    assert boxes
    for width, height in boxes:
        assert width / height == pytest.approx(nx / ny, rel=TOLERANCE)


@pytest.mark.parametrize("domain", DOMAINS)
def test_an_auto_aspect_snapshot_fills_cells_sized_for_its_data(
    render: Render, domain: tuple[int, int]
) -> None:
    """``aspect: auto`` stretches the panel to its cell, so the cell must already have
    the aspect of the data: within a quarter on matplotlib (its constrained layout takes
    margins of its own), exactly on Plotly."""
    nx, ny = domain
    spec = field_snapshot_figure(
        snapshot_result(nx, ny), PlotRolloutStaticConfig(aspect="auto")
    )

    for backend, tolerance in (("matplotlib", 0.25), ("plotly", TOLERANCE)):
        for width, height in panel_boxes(render(backend, spec)):
            assert width / height == pytest.approx(nx / ny, rel=tolerance)


@pytest.mark.parametrize(
    "builder", BUILDERS[:-1], ids=BUILDER_IDS[:-1]
)  # a figure title wider than its panels (correlation) letterboxes them
@pytest.mark.parametrize("domain", DOMAINS)
def test_plotly_panels_span_the_plotting_area_of_the_figure(
    render: Render, builder: Callable[[int, int], FigureSpec], domain: tuple[int, int]
) -> None:
    """A panel letterboxed in a cell of another aspect leaves its first and last row or
    column far from the edges of the area the margins leave."""
    figure = render("plotly", builder(*domain))
    assert isinstance(figure, go.Figure)

    width, height = panel_extent(figure)

    assert width >= 0.95
    assert height >= 0.95


@pytest.mark.parametrize("domain", DOMAINS)
def test_a_matplotlib_figure_is_filled_by_what_it_draws(
    render: Render, domain: tuple[int, int]
) -> None:
    """Without the tight crop of ``save``: the non-white pixels span most of the
    canvas."""
    figure = render("matplotlib", pair_figure(*domain))
    assert isinstance(figure, Figure)

    pixels = figure_rgba(figure)[:, :, :3].astype(np.int64)
    rows, cols = np.nonzero(np.abs(pixels - 255).max(axis=2) > 12)
    covered = (np.ptp(rows) + 1) * (np.ptp(cols) + 1)
    assert covered / (pixels.shape[0] * pixels.shape[1]) >= COVERAGE


# --- line panels have a fixed aspect, not a fixed height ------------------------------


@pytest.mark.parametrize("channels", [1, 3])
def test_a_line_panel_is_four_to_three_whatever_the_number_of_channels(
    render: Render, channels: int
) -> None:
    rng = np.random.default_rng(0)
    data = [rng.random((channels, 64)), rng.random((channels, 64))]
    spec = comparison_figure(data, "density", ComparisonOptions())

    boxes = panel_boxes(render("plotly", spec))

    assert len(boxes) == channels
    for width, height in boxes:
        assert width / height == pytest.approx(4.0 / 3.0, rel=TOLERANCE)


def test_the_height_of_a_line_figure_follows_its_number_of_rows() -> None:
    rng = np.random.default_rng(0)
    one, three = (
        comparison_figure([rng.random((c, 64))], "density", ComparisonOptions())
        for c in (1, 3)
    )

    assert three.size[0] == one.size[0]
    assert three.size[1] > 2 * one.size[1] * 0.9


# --- the policy itself ---------------------------------------------------------------


@pytest.mark.parametrize("aspect", [0.125, 0.25, 0.5, 1.0, 4.0 / 3.0, 2.0, 4.0, 8.0])
def test_a_panel_size_keeps_its_aspect_and_the_area_of_the_square_it_is_asked_for(
    aspect: float,
) -> None:
    width, height = panel_size(aspect, PANEL_IN)

    assert width / height == pytest.approx(aspect)
    assert width * height == pytest.approx(PANEL_IN**2)


@pytest.mark.parametrize("aspect", [1 / 16, 1 / 12, 12.0, 16.0, 50.0])
def test_an_extreme_aspect_is_scaled_to_the_limits_without_changing_it(
    aspect: float,
) -> None:
    width, height = panel_size(aspect, PANEL_IN)

    assert width / height == pytest.approx(aspect)
    assert max(width, height) <= MAX_SIDE_IN + 1e-9
    assert (
        min(width, height)
        >= min(MIN_SIDE_IN, MAX_SIDE_IN / max(aspect, 1 / aspect)) - 1e-9
    )


def test_a_wider_domain_makes_a_wider_and_a_taller_domain_a_taller_figure() -> None:
    wide = figure_size(((a_heatmap(512, 64),),))
    square = figure_size(((a_heatmap(64, 64),),))
    tall = figure_size(((a_heatmap(64, 512),),))

    assert wide[0] > square[0] > tall[0]
    assert tall[1] > square[1] > wide[1]
    assert wide[0] > wide[1]
    assert tall[1] > tall[0]


def test_the_size_grows_with_the_number_of_rows_and_columns() -> None:
    panel = a_heatmap(64, 64)
    one = figure_size(((panel,),))

    two_rows = figure_size(((panel,), (panel,)))
    two_columns = figure_size(((panel, panel),))

    assert two_rows[0] == one[0]
    assert two_rows[1] > one[1] + 3.0
    assert two_columns[1] == one[1]
    assert two_columns[0] > one[0] + 3.0


def test_a_column_is_as_wide_as_its_widest_panel() -> None:
    wide, square = a_heatmap(512, 64), a_heatmap(64, 64)

    mixed = figure_size(((wide,), (square,)))

    assert mixed[0] == pytest.approx(figure_size(((wide,),))[0])


def test_the_aspect_of_a_zoomed_heatmap_is_that_of_the_zoom() -> None:
    panel = HeatmapPanel(
        "",
        np.zeros((64, 64)),
        unit_edges(64),
        unit_edges(64),
        ColorScale("viridis", 0.0, 1.0),
        x_lim=(0.0, 40.0),
        y_lim=(0.0, 10.0),
    )

    assert panel_aspect(panel) == pytest.approx(4.0)


def test_a_colourbar_a_legend_and_titles_each_add_fixed_room() -> None:
    bare = ((a_heatmap(64, 64, colorbar=False),),)
    barred = ((a_heatmap(64, 64),),)
    titled = ((a_heatmap(64, 64, title="density", colorbar=False),),)

    assert margins(barred).right > margins(bare).right
    assert margins(bare, legend=True).right == pytest.approx(
        margins(bare).right + LEGEND_IN
    )
    assert margins(titled).top > margins(bare).top
    assert margins(bare, title=True).top > margins(bare).top
    assert margins(bare, subtitle=True).top > margins(bare).top
    assert margins(bare, shared_colorbar=True).right > margins(bare).right


def test_a_sized_figure_has_the_size_the_policy_gives_its_grid() -> None:
    grid = ((a_heatmap(512, 64), a_heatmap(512, 64)),)
    legend = (LegendEntry("wall", "red", "patch"),)

    spec = sized_figure(grid, title="t", legend=legend)

    assert spec.size == figure_size(grid, title=True, legend=True)
    assert spec.legend == legend
    assert spec.grid == grid
