# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/viz/rollout/video.py`: rollout files rendered to MP4.

The meta dict a render returns says what was drawn (panels, frames, layout); the files
are what real simulations of small cases write (see `tests/viz/conftest.py`). Frames
with masked cells warn about NaN, which is the renderer's own report and not what is
pinned.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import RendererBase
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.rollout.context import (
    RolloutVizContext,
    display_coordinates,
    load_rollout_context,
    resolve_plottable_fields,
)
from neurde.viz.rollout.fields import (
    TIME_CONVECTION_LABEL,
    FieldPanel,
    gradient_magnitude,
)
from neurde.viz.rollout.snapshot import load_analytic_reference
from neurde.viz.rollout.video import (
    render_1d_video,
    render_2d_panel_video,
    render_video,
    video_time_indices,
)
from neurde.viz.video import LABEL_BAR_PX, panel_upscale
from tests.support.videos import ink_extents

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

LBM_1D_FIELDS = ("density", "velocity", "pressure", "temperature")
PANEL_ROWS, PANEL_COLS = 4, 6
LABEL_BAR_H = LABEL_BAR_PX
# The panels are narrower than a video draws them: each cell is UP x UP pixels.
UP = panel_upscale(PANEL_COLS, 1)


type Opened = tuple[GroupedRolloutReader, RolloutVizContext, tuple[FieldPanel, ...]]


@contextmanager
def opened(path: Path, fields: Sequence[str] | None = None) -> Generator[Opened]:
    """The reader of *path*, its context and the panels production resolves *fields* to
    (every stored one when ``None``)."""
    with GroupedRolloutReader.open(path) as reader:
        ctx = load_rollout_context(reader)
        panels = resolve_plottable_fields(
            fields,
            dimension=ctx.dimension,
            observable_names=ctx.observable_names,
            reader=reader,
            discretization=ctx.discretization,
        )
        yield reader, ctx, panels


@pytest.mark.parametrize("show_reference", [False, True], ids=["bare", "reference"])
def test_a_one_dimensional_video_has_a_frame_per_time_index(
    sod_1d: Path, tmp_path: Path, show_reference: bool
) -> None:
    out = tmp_path / "out.mp4"

    with opened(sod_1d, LBM_1D_FIELDS) as (reader, ctx, panels):
        meta = render_1d_video(
            reader, ctx, out, fields=panels, fps=10, show_reference=show_reference
        )

    assert out.stat().st_size > 0
    assert meta["n_times"] == 3
    assert meta["shape"][0] == 3
    assert meta["show_reference"] is show_reference


@pytest.mark.parametrize("rollout", ["sod_1d", "sod_strip"])
def test_a_one_dimensional_video_frames_the_line_by_the_grid_it_draws(
    rollout: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Each panel's x limits hold the cells and not much else: they are not matplotlib's
    default of about +-0.05, which cells at 0.5, 1.5, ...

    are all outside of (a video of empty panels).
    """
    limits: list[list[tuple[float, float]]] = []
    suptitle = Figure.suptitle

    def recording(self: Figure, text: str, **kwargs: object) -> Text:
        limits.append([axes.get_xlim() for axes in self.axes])
        return suptitle(self, text, **kwargs)

    monkeypatch.setattr(Figure, "suptitle", recording)
    path: Path = request.getfixturevalue(rollout)

    with opened(path, LBM_1D_FIELDS) as (reader, ctx, panels):
        render_1d_video(reader, ctx, tmp_path / "out.mp4", fields=panels, fps=10)
        (x,) = display_coordinates(ctx)

    span = x.max() - x.min()
    assert len(limits) == 3
    for frame in limits:
        assert len(frame) == len(panels)
        for low, high in frame:
            assert low <= x.min()
            assert high >= x.max()
            assert high - low < 1.1 * span


def test_the_title_legend_and_panels_of_a_one_dimensional_video_do_not_overlap(
    sod_1d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frame title, the legend under it and the panels (their titles included) are
    stacked, as drawn (a rendered figure's extents, not its coordinates)."""
    stacks: list[tuple[float, float, float, float]] = []
    draw = Figure.draw

    def measuring(self: Figure, renderer: RendererBase) -> None:
        draw(self, renderer)
        (legend,) = self.legends
        (title,) = (text for text in self.texts if text.get_text().startswith("sod"))
        panel_tops = []
        for axes in self.axes:
            extent = axes.get_tightbbox(renderer)
            assert extent is not None
            panel_tops.append(extent.y1)
        stacks.append(
            (
                title.get_window_extent(renderer).y0,
                legend.get_window_extent(renderer).y1,
                legend.get_window_extent(renderer).y0,
                max(panel_tops),
            )
        )

    monkeypatch.setattr(Figure, "draw", measuring)

    with opened(sod_1d, LBM_1D_FIELDS) as (reader, ctx, panels):
        render_1d_video(reader, ctx, tmp_path / "out.mp4", fps=10, fields=panels)

    assert stacks
    for title_bottom, legend_top, legend_bottom, panels_top in stacks:
        assert title_bottom > legend_top
        assert legend_bottom > panels_top


def test_a_one_dimensional_video_streams_one_frame_per_time_index_to_the_file(
    sod_1d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.gif"

    with opened(sod_1d, LBM_1D_FIELDS) as (reader, ctx, panels):
        meta = render_1d_video(reader, ctx, out, fields=panels, fps=10)

    frames = iio.imread(out)
    assert frames.shape == (*meta["shape"], 3)
    assert frames.shape[0] == 3
    assert not np.array_equal(frames[0], frames[1])
    assert plt.get_fignums() == []


def test_a_one_dimensional_video_titles_its_frames_with_the_clock_it_shows(
    sod_1d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    titles: list[str] = []
    suptitle = Figure.suptitle
    monkeypatch.setattr(
        Figure,
        "suptitle",
        lambda self, text, **kwargs: (
            titles.append(text) or suptitle(self, text, **kwargs)
        ),
    )

    with opened(sod_1d, LBM_1D_FIELDS) as (reader, ctx, panels):
        render_1d_video(reader, ctx, tmp_path / "out.mp4", fields=panels, fps=10)

    assert len(titles) == 3
    assert all(TIME_CONVECTION_LABEL in title for title in titles)


def test_the_legend_of_a_one_dimensional_video_names_the_reference_and_the_solver(
    sod_1d: Path, tmp_path: Path, legends: list[list[object]]
) -> None:
    with opened(sod_1d, ("density",)) as (reader, ctx, panels):
        render_1d_video(reader, ctx, tmp_path / "out.mp4", fields=panels, fps=10)

    assert legends == [["Reference", "Solver"]]


def test_a_one_dimensional_gradient_video_draws_the_gradient_of_series_and_reference(
    sod_1d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every frame sets the y data of the solver line, then of the reference line (a
    matplotlib axis sets the data of its tick marks too, and a line starts as NaN: only
    a line of data is kept)."""
    drawn: list[np.ndarray] = []
    set_ydata = Line2D.set_ydata

    def recording(self: Line2D, y: np.ndarray) -> None:
        drawn.append(np.array(y))
        set_ydata(self, y)

    monkeypatch.setattr(Line2D, "set_ydata", recording)

    with opened(sod_1d, ("grad:density",)) as (reader, ctx, panels):
        render_1d_video(reader, ctx, tmp_path / "out.mp4", fields=panels, fps=10)
        (x,) = display_coordinates(ctx)
        frames = [y for y in drawn if y.shape == x.shape and not np.isnan(y).all()]
        for t, (series, reference) in enumerate(
            zip(frames[0::2], frames[1::2], strict=True)
        ):
            analytic = load_analytic_reference(reader, ctx, time_index=t)
            assert analytic is not None
            np.testing.assert_allclose(
                series, gradient_magnitude(reader.read_slab("density", t), (x,))
            )
            np.testing.assert_allclose(
                reference, gradient_magnitude(analytic["density"].numpy(), (x,))
            )

    assert len(frames) == 6


def test_a_single_field_panel_video_is_frames_of_the_display_grid(
    lbm_2d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "rho.mp4"

    with opened(lbm_2d, ("density",)) as (reader, ctx, panels):
        meta = render_2d_panel_video(reader, ctx, out, fields=panels, fps=10)

    assert out.stat().st_size > 0
    assert meta["shape"] == (3, 1, 4, 6)


def test_a_two_dimensional_gradient_video_follows_the_gradient_of_the_slab(
    lbm_2d_y_parabola: Path, tmp_path: Path
) -> None:
    """``density = j**2`` has the gradient 1, 2, 4, 5 (cell heights) on rows 0..3: the
    middle step is the larger one, where the density itself steepens row by row."""
    out = tmp_path / "gradient.gif"

    def column(field: str) -> np.ndarray:
        with opened(lbm_2d_y_parabola, (field,)) as (reader, ctx, panels):
            render_2d_panel_video(
                reader, ctx, out, fields=panels, fps=10, grayscale=True
            )
        frame = iio.imread(out)[0, -PANEL_ROWS * UP :, :, 0].astype(int)
        return frame[::UP, ::UP][::-1, 0]

    gradient_steps = np.diff(column("grad:density"))
    density_steps = np.diff(column("density"))

    assert gradient_steps[1] > gradient_steps[0]
    assert gradient_steps[1] > gradient_steps[2]
    assert np.all(np.diff(density_steps) > 0)


def test_a_gradient_panel_of_a_video_is_labelled_grad_and_its_field(
    lbm_2d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts: list[str] = []
    text = Figure.text

    def recording(self: Figure, x: float, y: float, s: str, **kwargs: str) -> Text:
        texts.append(s)
        return text(self, x, y, s, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(Figure, "text", recording)

    with opened(lbm_2d, ("grad:density",)) as (reader, ctx, panels):
        render_2d_panel_video(reader, ctx, tmp_path / "g.gif", fields=panels, fps=10)

    assert "grad density" in texts


def test_a_two_dimensional_video_draws_the_highest_y_at_the_top(
    lbm_2d_y_ramp: Path, tmp_path: Path
) -> None:
    """Snapshots show ``y`` upwards (``imshow(origin="lower")``); so does the video."""
    out = tmp_path / "ramp.gif"

    with opened(lbm_2d_y_ramp, ("density",)) as (reader, ctx, panels):
        render_2d_panel_video(reader, ctx, out, fields=panels, fps=10, grayscale=True)

    panel = iio.imread(out)[0, -PANEL_ROWS * UP :, :, 0].astype(int)[::UP, ::UP]
    assert np.all(np.diff(panel, axis=0) < 0)
    assert np.all(np.diff(panel, axis=1) == 0)


def test_the_overlay_legend_of_a_two_dimensional_video_fits_each_label_to_its_cell(
    cylinder_2d: Path, tmp_path: Path
) -> None:
    """The footer lists the boundary styles of the recording, one cell each, under a
    panel only 20 cells (160 px) wide: its labels shrink to their cell."""
    out = tmp_path / "overlay.gif"

    with opened(cylinder_2d, ("density",)) as (reader, ctx, panels):
        meta = render_2d_panel_video(reader, ctx, out, fields=panels, fps=10)

    _, _, height, width = meta["shape"]
    frame = iio.imread(out)[0]
    footer = frame[LABEL_BAR_H + height * panel_upscale(width, 1) :]
    cells = ink_extents(footer, 2)
    assert footer.shape[0] > 1
    assert all(extent is not None for extent in cells)
    for extent in cells:
        assert extent is not None
        assert extent[1] <= footer.shape[1] // 2 - 3


def test_a_video_of_a_thinned_rollout_draws_only_the_recorded_frames(
    lbm_2d_thinned: Path, tmp_path: Path
) -> None:
    with opened(lbm_2d_thinned, ("density", "pressure")) as (reader, ctx, panels):
        slots = reader.recorded_slots().tolist()
        every_other = video_time_indices(reader, 2)
        meta = render_2d_panel_video(
            reader, ctx, tmp_path / "panels.mp4", fields=panels, fps=10
        )
        n_times = reader.meta().n_times

    assert 0 < len(slots) < n_times
    assert every_other == slots[::2]
    assert meta["shape"][0] == len(slots)


def test_a_two_dimensional_video_colours_each_panel_by_what_its_field_means(
    lbm_2d: Path, tmp_path: Path
) -> None:
    """With no map named, a signed field (velocity) is drawn on the diverging map and a
    positive one (density) on the sequential map, in one video."""

    def panels_drawn(cmap: str | None) -> list[np.ndarray]:
        out = tmp_path / f"{cmap}.gif"
        with opened(lbm_2d, ("density", "velocity")) as (reader, ctx, panels):
            render_2d_panel_video(reader, ctx, out, fields=panels, fps=10, cmap=cmap)
        frame = iio.imread(out)[0]
        height = LABEL_BAR_H + PANEL_ROWS * UP
        return [frame[i * height + LABEL_BAR_H : (i + 1) * height] for i in range(3)]

    by_meaning, sequential, diverging = (
        panels_drawn(None),
        panels_drawn("viridis"),
        panels_drawn("RdBu_r"),
    )

    np.testing.assert_array_equal(by_meaning[0], sequential[0])
    for component in (1, 2):
        np.testing.assert_array_equal(by_meaning[component], diverging[component])
        assert not np.array_equal(sequential[component], diverging[component])
    assert not np.array_equal(sequential[0], diverging[0])


def test_a_panel_video_tiles_one_panel_per_field_and_bounds_each(
    lbm_2d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "panels.mp4"

    with opened(lbm_2d, ("density", "velocity", "temperature")) as (
        reader,
        ctx,
        panels,
    ):
        meta = render_2d_panel_video(reader, ctx, out, fields=panels, fps=10)

    assert out.stat().st_size > 0
    assert meta["shape"] == (3, 4, 4, 6)
    assert meta["tile_rows"] == 4
    assert len(meta["panel_bounds"]) == 4


def test_a_two_dimensional_video_of_every_stored_panel_stacks_them_all(
    lbm_2d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "default.mp4"

    with opened(lbm_2d) as (reader, ctx, panels):
        meta = render_video(reader, ctx, out, fields=panels, fps=10)

    assert out.stat().st_size > 0
    assert meta["fields"] == panels
    assert meta["tile_rows"] == len(panels) == 7


def test_a_strip_is_drawn_as_line_panels_not_tiles(
    sod_strip: Path, tmp_path: Path
) -> None:
    out = tmp_path / "strip.mp4"

    with opened(sod_strip) as (reader, ctx, panels):
        meta = render_video(reader, ctx, out, fields=panels, fps=10)

    assert out.stat().st_size > 0
    assert FieldPanel("density") in meta["fields"]
    assert "tile_rows" not in meta
