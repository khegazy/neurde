# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""What a figure spec refuses and derives: `neurde/viz/figures/spec.py`."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from neurde.viz.figures.spec import (
    LINE_WIDTH_PT,
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LinePanel,
    Overlay,
    Series,
    SeriesStyle,
    unit_edges,
)

SCALE = ColorScale("viridis", 0.0, 1.0)


def a_heatmap(
    ny: int = 2, nx: int = 3, overlays: tuple[Overlay, ...] = ()
) -> HeatmapPanel:
    return HeatmapPanel(
        title="t",
        values=np.zeros((ny, nx)),
        x_edges=np.arange(nx + 1) - 0.5,
        y_edges=np.arange(ny + 1) - 0.5,
        scale=SCALE,
        overlays=overlays,
    )


def test_heatmap_edges_must_bound_every_cell() -> None:
    with pytest.raises(ValueError, match="do not bound"):
        HeatmapPanel("t", np.zeros((2, 3)), np.arange(3.0), np.arange(3.0), SCALE)


def test_an_overlay_mask_must_match_the_heatmap_values() -> None:
    layer = Overlay(np.ones((3, 3), dtype=bool), "k", "l", "#000000", None, "surface")

    with pytest.raises(ValueError, match="does not match"):
        a_heatmap(overlays=(layer,))


def test_a_series_must_match_the_x_of_its_panel() -> None:
    with pytest.raises(ValueError, match="does not match"):
        LinePanel("t", np.arange(4.0), (Series("s", np.zeros(3), "k"),), (0.0, 1.0))


def test_a_log_x_axis_needs_positive_x() -> None:
    series = (Series("s", np.zeros(3), "k"),)

    with pytest.raises(ValueError, match="log x axis"):
        LinePanel("t", np.arange(3.0), series, (0.0, 1.0), x_scale="log")

    panel = LinePanel("t", np.arange(1.0, 4.0), series, (0.0, 1.0), x_scale="log")
    assert panel.x_scale == "log"


def test_a_series_is_solid_and_the_standard_width_unless_told_otherwise() -> None:
    line = Series("s", np.zeros(3), "k")

    assert (line.dash, line.width) == ("solid", LINE_WIDTH_PT)


@pytest.mark.parametrize(
    ("kind", "alpha"),
    [
        pytest.param("surface", 0.40, id="surface"),
        pytest.param("interior", 0.28, id="interior"),
    ],
)
def test_an_overlay_is_tinted_by_its_kind(kind: str, alpha: float) -> None:
    layer = Overlay(np.ones((2, 2), dtype=bool), "k", "l", "#000000", None, kind)

    assert layer.alpha == alpha


@pytest.mark.parametrize(
    "grid",
    [
        pytest.param((), id="no-rows"),
        pytest.param(((a_heatmap(),), (a_heatmap(), None)), id="ragged"),
    ],
)
def test_a_figure_grid_is_a_rectangle(
    grid: tuple[tuple[HeatmapPanel | None, ...], ...],
) -> None:
    with pytest.raises(ValueError, match="equal length"):
        FigureSpec(grid=grid, size=(3.0, 3.0))


A_LINE = LinePanel(
    title="l",
    x=np.arange(3.0),
    series=(Series("a", np.ones(3), "red"),),
    y_lim=(0.5, 2.0),
)


def test_a_log_axis_needs_positive_limits() -> None:
    with pytest.raises(ValueError, match="positive limits"):
        replace(A_LINE, y_scale="log", y_lim=(0.0, 2.0))


def test_a_symlog_axis_may_span_zero_but_needs_a_positive_threshold() -> None:
    assert replace(A_LINE, y_scale="symlog", y_lim=(-1.0, 2.0)).y_scale == "symlog"
    with pytest.raises(ValueError, match="y_linthresh"):
        replace(A_LINE, y_scale="symlog", y_linthresh=0.0)


def test_a_heatmap_shows_its_cell_edges_unless_limits_zoom_it() -> None:
    whole = a_heatmap()
    zoomed = HeatmapPanel(
        "t",
        np.zeros((2, 3)),
        np.arange(4.0),
        np.arange(3.0),
        SCALE,
        x_lim=(0.5, 1.5),
    )

    assert (whole.x_range, whole.y_range) == ((-0.5, 2.5), (-0.5, 1.5))
    assert (zoomed.x_range, zoomed.y_range) == ((0.5, 1.5), (0.0, 2.0))


def test_unit_edges_bound_cells_centred_on_the_integers() -> None:
    np.testing.assert_array_equal(unit_edges(3), [-0.5, 0.5, 1.5, 2.5])


def test_a_shared_colourbar_replaces_the_colourbars_of_the_panels() -> None:
    bare = HeatmapPanel(
        "t", np.zeros((2, 3)), np.arange(4.0), np.arange(3.0), SCALE, colorbar=False
    )

    spec = FigureSpec(grid=((bare, bare),), size=(4.0, 2.0), colorbar_label="z")

    assert spec.colorbar_label == "z"


@pytest.mark.parametrize(
    "panel",
    [
        pytest.param(a_heatmap(), id="a-panel-keeps-its-own-colourbar"),
        pytest.param(
            HeatmapPanel(
                "t",
                np.zeros((2, 3)),
                np.arange(4.0),
                np.arange(3.0),
                ColorScale("viridis", 0.0, 2.0),
                colorbar=False,
            ),
            id="another-scale",
        ),
    ],
)
def test_a_shared_colourbar_needs_panels_without_their_own_and_on_one_scale(
    panel: HeatmapPanel,
) -> None:
    bare = HeatmapPanel(
        "t", np.zeros((2, 3)), np.arange(4.0), np.arange(3.0), SCALE, colorbar=False
    )

    with pytest.raises(ValueError, match="shared colourbar"):
        FigureSpec(grid=((bare, panel),), size=(4.0, 2.0), colorbar_label="z")


def test_a_shared_colourbar_needs_a_heatmap() -> None:
    with pytest.raises(ValueError, match="needs a heatmap"):
        FigureSpec(grid=((A_LINE,),), size=(4.0, 2.0), colorbar_label="z")


def test_a_series_style_draws_a_series_and_lists_a_legend_entry_of_one_look() -> None:
    style = SeriesStyle("Reference", "#545454", 0.9)
    values = np.arange(3.0)

    series, entry = style.series(values), style.legend_entry()

    assert (series.label, series.color, series.alpha) == ("Reference", "#545454", 0.9)
    assert series.values is values
    assert (entry.label, entry.color, entry.kind, entry.alpha) == (
        "Reference",
        "#545454",
        "line",
        0.9,
    )
