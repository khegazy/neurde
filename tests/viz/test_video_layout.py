# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Label bars and panel size of a video: `neurde/viz/video.py`.

Read off the GIF `stream_panel_video` writes (it keeps every pixel): a header bar across
the frame carries the per-frame label, a bar above each row of panels carries the static
label of each panel, and a panel narrower than `MIN_PANEL_PX` is upscaled by an integer
factor of nearest-neighbour blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from neurde.viz.video import (
    LABEL_BAR_PX,
    LABEL_GREY,
    LABEL_MAX_PT,
    LABEL_MIN_PT,
    MAX_FRAME_PX,
    MIN_PANEL_PX,
    fitted_label,
    panel_upscale,
    stream_panel_video,
)
from tests.support.videos import ink_extents

PANEL_H = 4
LABEL_MARGIN_PX = 2

PANEL_LABELS = (
    "density pred",
    "velocity target-pred",
    "a panel label far too long for any panel of the video",
)


def encode(
    path: Path,
    *,
    panel_width: int,
    labels: Sequence[str],
    frames: int = 1,
    frame_label: Callable[[int], str] | None = None,
    tile_rows: int = 1,
    grayscale: bool = False,
) -> np.ndarray:
    """The ``(frames, height, width, 3)`` GIF of ``frames`` frames of ramps ``PANEL_H``
    x ``panel_width`` cells, one panel per label."""
    ramp = np.tile(np.arange(panel_width, dtype=np.float64), (len(labels), PANEL_H, 1))
    stream_panel_video(
        path,
        time_indices=range(frames),
        load_slabs=lambda t: ramp + t,
        panel_labels=labels,
        tile_rows=tile_rows,
        frame_label=frame_label,
        grayscale=grayscale,
    )
    return iio.imread(path)


# --- label bars --------------------------------------------------------------------


@pytest.mark.parametrize("label", PANEL_LABELS, ids=["short", "real", "too-long"])
@pytest.mark.parametrize(
    ("panel_width", "n_panels"),
    [
        pytest.param(6, 3, id="6px-upscaled"),
        pytest.param(48, 3, id="48px-upscaled"),
        pytest.param(64, 3, id="64px-upscaled"),
        pytest.param(160, 3, id="160px"),
        pytest.param(256, 3, id="256px"),
        pytest.param(48, 40, id="48px-capped-to-a-narrow-cell"),
    ],
)
def test_a_panel_label_never_touches_or_leaves_its_cell_of_the_bar(
    tmp_path: Path, panel_width: int, n_panels: int, label: str
) -> None:
    frame = encode(
        tmp_path / "labels.gif", panel_width=panel_width, labels=[label] * n_panels
    )[0]

    bar = frame[:LABEL_BAR_PX]
    cell_px = bar.shape[1] // n_panels
    extents = ink_extents(bar, n_panels)
    assert all(extent is not None for extent in extents)
    for extent in extents:
        assert extent is not None
        first, last, top, bottom = extent
        assert first >= LABEL_MARGIN_PX
        assert last <= cell_px - 1 - LABEL_MARGIN_PX
        assert top >= 1
        assert bottom <= LABEL_BAR_PX - 2


@pytest.fixture
def fig() -> Generator[Figure]:
    figure = plt.figure(dpi=100)
    yield figure
    plt.close(figure)


def test_a_label_that_fits_is_drawn_at_the_largest_size(fig: Figure) -> None:
    assert fitted_label(fig, "density", 400.0) == ("density", LABEL_MAX_PT)


def test_a_label_a_little_too_wide_shrinks_but_is_kept_whole(fig: Figure) -> None:
    text = "velocity target-pred"
    _, widest = fitted_label(fig, text, 1e6)
    assert widest == LABEL_MAX_PT

    shown, size = fitted_label(fig, text, 120.0)

    assert shown == text
    assert LABEL_MIN_PT < size < LABEL_MAX_PT


def test_a_label_too_wide_at_the_smallest_size_ends_in_an_ellipsis(
    fig: Figure,
) -> None:
    text = PANEL_LABELS[-1]

    shown, size = fitted_label(fig, text, 120.0)

    assert size == LABEL_MIN_PT
    assert shown.endswith("…")
    assert text.startswith(shown[:-1].rstrip())
    assert 1 < len(shown) < len(text)


def test_an_ellipsis_never_cuts_a_formula_open(fig: Figure) -> None:
    for width in range(20, 200, 7):
        shown, _ = fitted_label(
            fig, r"$t_\mathrm{conv}$=0.1234 $u_0$ target-pred", width
        )
        assert shown.count("$") % 2 == 0


def test_a_cell_too_narrow_for_any_text_is_left_empty(fig: Figure) -> None:
    assert fitted_label(fig, "density pred", 2.0)[0] == ""


def test_every_panel_label_stays_inside_its_cell_in_every_row_of_a_grid(
    tmp_path: Path,
) -> None:
    labels = list(PANEL_LABELS) + ["density target"]
    frame = encode(tmp_path / "grid.gif", panel_width=48, labels=labels, tile_rows=2)[0]

    row_height = LABEL_BAR_PX + PANEL_H * panel_upscale(48, 2) * 1
    for row in range(2):
        bar = frame[row * row_height : row * row_height + LABEL_BAR_PX]
        for extent in ink_extents(bar, 2):
            assert extent is not None
            assert extent[0] >= LABEL_MARGIN_PX
            assert extent[1] <= bar.shape[1] // 2 - 1 - LABEL_MARGIN_PX


# --- header bar ------------------------------------------------------------------


def test_the_header_is_a_bar_across_the_whole_frame_above_the_panel_label_bars(
    tmp_path: Path,
) -> None:
    labels = ["density pred", "density target", "density target-pred"]
    plain = encode(tmp_path / "plain.gif", panel_width=48, labels=labels)
    headed = encode(
        tmp_path / "headed.gif",
        panel_width=48,
        labels=labels,
        frame_label=lambda t: "dt=5  t=0.5",
    )

    assert headed.shape[1] == plain.shape[1] + LABEL_BAR_PX
    np.testing.assert_array_equal(headed[0, LABEL_BAR_PX:], plain[0])
    (extent,) = ink_extents(headed[0, :LABEL_BAR_PX], 1)
    assert extent is not None
    width = headed.shape[2]
    assert extent[0] > width // 4
    assert extent[1] < 3 * width // 4
    assert abs((extent[0] + extent[1]) / 2 - width / 2) < 0.05 * width


def test_the_header_names_each_frame_and_the_panel_labels_do_not_change(
    tmp_path: Path,
) -> None:
    asked: list[int] = []

    def label(t: int) -> str:
        asked.append(t)
        return f"dt={5 * t}"

    frames = encode(
        tmp_path / "per-frame.gif",
        panel_width=48,
        labels=["density pred", "density target"],
        frames=3,
        frame_label=label,
    )

    headers = frames[:, :LABEL_BAR_PX]
    panel_bars = frames[:, LABEL_BAR_PX : 2 * LABEL_BAR_PX]
    assert asked == [0, 1, 2]
    assert not np.array_equal(headers[0], headers[1])
    assert not np.array_equal(headers[1], headers[2])
    np.testing.assert_array_equal(panel_bars[0], panel_bars[1])
    np.testing.assert_array_equal(panel_bars[0], panel_bars[2])


def test_a_header_wider_than_the_frame_is_fitted_not_clipped(tmp_path: Path) -> None:
    frame = encode(
        tmp_path / "header.gif",
        panel_width=48,
        labels=["a"],
        frame_label=lambda t: "dt=100000  " + "t_conv=0.123456789 " * 4,
    )[0]

    (extent,) = ink_extents(frame[:LABEL_BAR_PX], 1)
    assert extent is not None
    assert extent[0] >= LABEL_MARGIN_PX
    assert extent[1] <= frame.shape[1] - 1 - LABEL_MARGIN_PX


def test_static_labels_are_drawn_once_and_the_header_once_per_distinct_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a label bar is drawn on a canvas: the panels are coloured as arrays."""
    draws: list[FigureCanvasAgg] = []
    draw = FigureCanvasAgg.draw

    def counting_draw(self: FigureCanvasAgg) -> None:
        draws.append(self)
        draw(self)

    monkeypatch.setattr(FigureCanvasAgg, "draw", counting_draw)

    encode(
        tmp_path / "same.gif",
        panel_width=48,
        labels=["a", "b"],
        frames=5,
        tile_rows=2,
        frame_label=lambda t: "same",
    )
    after_same_header = len(draws)
    encode(
        tmp_path / "each.gif",
        panel_width=48,
        labels=["a", "b"],
        frames=5,
        tile_rows=2,
        frame_label=lambda t: f"dt={t}",
    )

    assert after_same_header == 2 + 1
    assert len(draws) - after_same_header == 2 + 5


# --- integer upscale ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("panel_width", "factor"),
    [
        (1, 160),
        (6, 27),
        (48, 4),
        (64, 3),
        (79, 3),
        (80, 2),
        (159, 2),
        (160, 1),
        (512, 1),
    ],
)
def test_a_narrow_panel_is_repeated_by_the_smallest_factor_that_reaches_the_minimum(
    panel_width: int, factor: int
) -> None:
    assert panel_upscale(panel_width, 1) == factor
    assert factor * panel_width >= MIN_PANEL_PX
    assert (factor - 1) * panel_width < MIN_PANEL_PX or factor == 1


@pytest.mark.parametrize(
    ("panel_width", "n_cols", "factor"),
    [
        pytest.param(40, 12, 4, id="just-fits"),
        pytest.param(40, 13, 3, id="lowered-once"),
        pytest.param(40, 48, 1, id="lowered-to-one"),
        pytest.param(2000, 1, 1, id="already-wider-than-the-cap"),
    ],
)
def test_the_frame_width_cap_lowers_the_factor(
    tmp_path: Path, panel_width: int, n_cols: int, factor: int
) -> None:
    assert panel_upscale(panel_width, n_cols) == factor
    frame = encode(
        tmp_path / "cap.gif", panel_width=panel_width, labels=["p"] * n_cols
    )[0]

    assert frame.shape[1] == n_cols * panel_width * factor
    assert frame.shape[1] <= max(MAX_FRAME_PX, n_cols * panel_width)


def test_upscaling_repeats_cells_as_square_blocks_of_the_exact_colour(
    tmp_path: Path,
) -> None:
    """A 4 x 40 panel is drawn 4 times larger; fed 4 times larger already it is drawn as
    it is, and the two frames agree to the last pixel."""
    rng = np.random.default_rng(3)
    cells = rng.integers(0, 8, size=(1, PANEL_H, 40)).astype(np.float64)
    assert panel_upscale(40, 1) == 4
    small, large = tmp_path / "small.gif", tmp_path / "large.gif"
    for path, data in (
        (small, cells),
        (large, cells.repeat(4, axis=1).repeat(4, axis=2)),
    ):
        stream_panel_video(
            path,
            time_indices=range(1),
            load_slabs=lambda t, data=data: data,
            panel_labels=[""],
            tile_rows=1,
            grayscale=True,
        )

    upscaled, reference = (
        iio.imread(path)[0, LABEL_BAR_PX:] for path in (small, large)
    )
    blocks = upscaled[:, :, 0].reshape(PANEL_H, 4, 40, 4)
    np.testing.assert_array_equal(upscaled, reference)
    assert np.ptp(blocks, axis=(1, 3)).max() == 0
    assert len(np.unique(upscaled[:, :, 0])) == len(np.unique(cells))


def test_a_panel_already_wide_enough_is_not_resampled(tmp_path: Path) -> None:
    frame = encode(
        tmp_path / "wide.gif", panel_width=MIN_PANEL_PX, labels=["p"], grayscale=True
    )[0]

    assert frame.shape[:2] == (LABEL_BAR_PX + PANEL_H, MIN_PANEL_PX)
    row = frame[-1, :, 0].astype(int)
    assert np.all(np.diff(row) >= 0)
    assert row[-1] - row[0] >= 250


def test_the_label_bar_background_is_the_one_grey(tmp_path: Path) -> None:
    frame = encode(tmp_path / "grey.gif", panel_width=48, labels=[""])[0]

    np.testing.assert_array_equal(frame[:LABEL_BAR_PX], LABEL_GREY)
