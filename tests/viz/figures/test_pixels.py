# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where the data lands on screen and what colours the PNGs hold: the pixel checks of every
static figure (the comparison, heatmap, snapshot and
correlation specs on the matplotlib backend).

A figure is rendered and read back at the pixel under a known cell, so a swapped axis, a
flipped origin or a changed colour map fails here whatever the axes objects say. The
files the backend writes are decoded with PIL. `tests/viz/figures` pins the arrays,
limits and captions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from neurde.config.components.plots import PlotRolloutStaticConfig
from neurde.viz.figures.backends.base import get_backend, save_figure
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.correlation import correlation_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.build.snapshot import field_snapshot_figure
from neurde.viz.figures.spec import FigureSpec
from PIL import Image

ROWS, COLS = 3, 5
type Panel = tuple[Figure, Axes, ScalarMappable]
type Shot = Callable[[np.ndarray], Panel]


@pytest.fixture(autouse=True)
def release_figures() -> Iterator[None]:
    yield
    plt.close("all")


def a_hot_cell(row: int, col: int, rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    field = np.zeros((rows, cols))
    field[row, col] = 1.0
    return field


def first_panel(fig: Figure) -> Panel:
    """The first heatmap that owns a colorbar, with its axes."""
    for ax in fig.axes:
        for artist in (*ax.images, *ax.collections):
            if artist.colorbar is not None:
                return fig, ax, artist
    raise AssertionError("no heatmap with a colorbar in the figure")


def comparison(data: list[np.ndarray], **options: object) -> Figure:
    spec = comparison_figure(data, "lb", ComparisonOptions.model_validate(options))
    return get_backend("matplotlib").render(spec)


def of_pair(a: np.ndarray) -> Panel:
    """``a`` is ``(ny, nx)``; a comparison takes physical ``(nx, ny)``."""
    return first_panel(comparison([a.T[None], a.T[None]]))


def of_lone(a: np.ndarray) -> Panel:
    return first_panel(comparison([a.T[None]]))


def of_scalar_heatmap(a: np.ndarray) -> Panel:
    return first_panel(get_backend("matplotlib").render(heatmap_figure(a)))


def of_snapshot(a: np.ndarray) -> Panel:
    rows, cols = a.shape
    result = {
        "x": torch.arange(cols, dtype=torch.float64),
        "y": torch.arange(rows, dtype=torch.float64),
        "t": 0.0,
        "density": torch.tensor(a),
    }
    spec = field_snapshot_figure(result, PlotRolloutStaticConfig())
    return first_panel(get_backend("matplotlib").render(spec))


def of_correlation(a: np.ndarray) -> Panel:
    spec = correlation_figure([(0, 1, a)], channel_labels=["a", "b"], title="t")
    return first_panel(get_backend("matplotlib").render(spec))


SHOTS = [
    pytest.param(of_pair, id="comparison-pair"),
    pytest.param(of_lone, id="comparison-lone"),
    pytest.param(of_scalar_heatmap, id="scalar-heatmap"),
    pytest.param(of_snapshot, id="snapshot-2d"),
    pytest.param(of_correlation, id="correlation-matrix"),
]


def cell_centre(artist: ScalarMappable, row: int, col: int) -> tuple[float, float]:
    """Data coordinates of the centre of cell ``array[row, col]``."""
    if isinstance(artist, QuadMesh):
        corners = np.asarray(artist.get_coordinates())[row : row + 2, col : col + 2]
        x, y = corners.reshape(-1, 2).mean(axis=0)
        return float(x), float(y)
    assert isinstance(artist, AxesImage)
    x0, x1, y0, y1 = artist.get_extent()
    n_rows, n_cols = np.asarray(artist.get_array()).shape
    return (
        x0 + (col + 0.5) * (x1 - x0) / n_cols,
        y0 + (row + 0.5) * (y1 - y0) / n_rows,
    )


def colour_under(panel: Panel, row: int, col: int) -> np.ndarray:
    """The rendered RGB at the centre of cell ``array[row, col]``."""
    fig, ax, artist = panel
    canvas = FigureCanvasAgg(fig)  # a closed figure has lost its canvas
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())
    x, y = ax.transData.transform(cell_centre(artist, row, col))
    return pixels[pixels.shape[0] - 1 - int(y), int(x), :3].astype(float)


def level_colour(artist: ScalarMappable, value: float) -> np.ndarray:
    return 255.0 * np.asarray(artist.to_rgba(np.array([value]))[0, :3])


def hot_corners(panel: Panel) -> set[tuple[int, int]]:
    """The corner cells of the array that render as the colour of 1 rather than 0."""
    _, _, artist = panel
    n_rows, n_cols = np.asarray(artist.get_array()).shape
    hot, cold = level_colour(artist, 1.0), level_colour(artist, 0.0)
    found = set()
    for row in (0, n_rows - 1):
        for col in (0, n_cols - 1):
            seen = colour_under(panel, row, col)
            if np.linalg.norm(seen - hot) < np.linalg.norm(seen - cold):
                found.add((row, col))
    return found


# --- orientation: the first array axis is vertical and runs upward -------------------


@pytest.mark.parametrize("shot", SHOTS)
@pytest.mark.parametrize(
    ("row", "col"),
    [
        pytest.param(0, 0, id="a00-bottom-left"),
        pytest.param(0, COLS - 1, id="a0last-bottom-right"),
        pytest.param(ROWS - 1, 0, id="alast0-top-left"),
        pytest.param(ROWS - 1, COLS - 1, id="alastlast-top-right"),
    ],
)
def test_the_hot_cell_of_a_2d_array_lands_with_its_first_index_up_and_its_second_right(
    shot: Shot, row: int, col: int
) -> None:
    panel = shot(a_hot_cell(row, col))

    assert hot_corners(panel) == {(row, col)}


def test_the_comparison_figure_and_the_snapshot_draw_an_nx_ny_array_alike() -> None:
    nx, ny = COLS, ROWS
    stored = a_hot_cell(nx - 1, 0, rows=nx, cols=ny)  # a[ix, iy] with ix = last, iy = 0

    comparison_panel = first_panel(comparison([stored[None], stored[None]]))
    # the snapshot path hands its plotter the stored layout transposed to (ny, nx)
    snapshot = of_snapshot(stored.T)

    # ix runs rightward and iy up in both: bottom-right
    assert hot_corners(comparison_panel) == {(0, nx - 1)}
    assert hot_corners(snapshot) == {(0, nx - 1)}


# --- PNG files ---------------------------------------------------------------------


def save_png(spec: FigureSpec, path: Path) -> None:
    save_figure(get_backend("matplotlib"), spec, path)


def default_map_levels(n: int) -> list[np.ndarray]:
    """The RGB of ``n`` equally spaced levels of the default colour map, 0 to 1."""
    return [
        255.0 * np.asarray(colormaps["viridis"](v)[:3]) for v in np.linspace(0, 1, n)
    ]


def png_colour_counts(path: Path, colours: list[np.ndarray]) -> list[int]:
    """How many pixels of the decoded PNG sit within 2 levels of each colour."""
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    return [int((np.abs(pixels - c).max(axis=-1) <= 2).sum()) for c in colours]


def test_a_2x2_heatmap_png_holds_the_four_viridis_levels_in_equal_areas(
    tmp_path: Path,
) -> None:
    save_png(heatmap_figure(np.array([[0.0, 1.0], [2.0, 3.0]])), tmp_path / "heat.png")

    counts = png_colour_counts(tmp_path / "heat.png", default_map_levels(4))

    assert min(counts) > 1000
    assert max(counts) - min(counts) <= 0.05 * max(counts)


def test_a_lone_2x2_dataset_png_holds_the_four_viridis_levels_in_equal_areas(
    tmp_path: Path,
) -> None:
    save_png(
        comparison_figure(
            [np.array([[[0.0, 1.0], [2.0, 3.0]]])], "lb", ComparisonOptions()
        ),
        tmp_path / "lone.png",
    )

    counts = png_colour_counts(tmp_path / "lone.png", default_map_levels(4))

    assert min(counts) > 500
    assert max(counts) - min(counts) <= 0.05 * max(counts)


def test_a_symmetric_pair_png_shows_positive_values_red_and_negative_values_blue(
    tmp_path: Path,
) -> None:
    field = np.where(np.arange(4) < 2, 1.0, -1.0) * np.ones((3, 4))
    save_png(
        comparison_figure(
            [field[None], field[None]], "lb", ComparisonOptions(symmetric=True)
        ),
        tmp_path / "sym.png",
    )
    red = 255.0 * np.asarray(colormaps["RdBu_r"](1.0)[:3])
    blue = 255.0 * np.asarray(colormaps["RdBu_r"](0.0)[:3])

    red_count, blue_count = png_colour_counts(tmp_path / "sym.png", [red, blue])

    assert red[0] > red[2] and blue[2] > blue[0]
    assert red_count > 500
    assert abs(red_count - blue_count) <= 0.05 * red_count


def test_the_pair_png_widens_with_its_channels_and_keeps_its_height(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    for channels in (1, 3):
        data = rng.standard_normal((channels, 4, 4))
        save_png(
            comparison_figure([data, data + 1.0], "lb", ComparisonOptions()),
            tmp_path / f"c{channels}.png",
        )

    one = Image.open(tmp_path / "c1.png")
    three = Image.open(tmp_path / "c3.png")
    assert three.width > 2 * one.width
    assert three.height == pytest.approx(one.height, rel=0.1)
