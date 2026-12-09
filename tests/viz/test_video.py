# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Video layout and colour calibration: `neurde/viz/video.py`.

The tiling is read off the files `stream_panel_video` writes (GIF keeps every pixel and
the duration of each frame; an MP4 is what the encoder makes of the frame size), not off
private helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from matplotlib import colormaps
from neurde.viz.figures.scale import HIGH_PERCENTILE, LOW_PERCENTILE, percentile_range
from neurde.viz.video import (
    LABEL_BAR_PX,
    panel_upscale,
    resolve_linear_panel_tile_rows,
    stream_panel_video,
)
from PIL import Image, ImageSequence

PANEL_H, PANEL_W = 4, 6
LABEL_BAR_H = LABEL_BAR_PX
# Each cell of a panel this narrow is a block of UP x UP pixels in the frame.
UP = panel_upscale(PANEL_W, 1)
PANEL_PX_H, PANEL_PX_W = PANEL_H * UP, PANEL_W * UP


def panels_of(*rows: Sequence[float]) -> np.ndarray:
    """``(C, PANEL_H, W)`` slabs: panel ``c`` holds ``rows[c]`` along x, constant in
    y."""
    return np.stack(
        [np.tile(np.asarray(row, dtype=np.float64), (PANEL_H, 1)) for row in rows]
    )


def test_landscape_panels_are_stacked_vertically() -> None:
    assert resolve_linear_panel_tile_rows(100, 600, 5) == 5


def test_portrait_panels_are_stacked_horizontally() -> None:
    assert resolve_linear_panel_tile_rows(600, 100, 5) == 1


@pytest.mark.parametrize(
    ("n_panels", "tile_rows", "rows", "cols"),
    [
        pytest.param(5, 5, 5, 1, id="linear-stack"),
        pytest.param(5, 1, 1, 5, id="linear-strip"),
        pytest.param(4, 2, 2, 2, id="square-grid"),
        pytest.param(5, 2, 2, 3, id="one-empty-cell"),
    ],
)
def test_frames_are_tiled_into_exactly_rows_by_columns_of_panels(
    tmp_path: Path, n_panels: int, tile_rows: int, rows: int, cols: int
) -> None:
    levels = np.arange(n_panels, dtype=np.float64)
    # A frame a GIF would merge with its neighbour is stored once: the second differs.
    data = np.broadcast_to(
        levels[None, :, None, None], (2, n_panels, PANEL_H, PANEL_W)
    ).copy()
    data[1] += 0.5
    out = tmp_path / "tiled.gif"

    stream_panel_video(
        out,
        time_indices=range(2),
        load_slabs=lambda t: data[t],
        panel_labels=[str(c) for c in range(n_panels)],
        tile_rows=tile_rows,
        grayscale=True,
    )

    frames = iio.imread(out)
    assert frames.shape[:3] == (
        2,
        rows * (LABEL_BAR_H + PANEL_PX_H),
        cols * PANEL_PX_W,
    )


def test_panels_are_laid_out_row_major(tmp_path: Path) -> None:
    levels = np.array([0.0, 0.25, 0.5, 1.0])
    data = np.broadcast_to(levels[None, :, None, None], (1, 4, PANEL_H, PANEL_W)).copy()
    out = tmp_path / "tiled.gif"

    stream_panel_video(
        out,
        time_indices=range(1),
        load_slabs=lambda t: data[t],
        panel_labels=["a", "b", "c", "d"],
        tile_rows=2,
        scale_groups=[0, 0, 0, 0],
        grayscale=True,
    )

    frame = iio.imread(out)[0, :, :, 0].astype(float)
    blocks = [
        frame[
            r * (LABEL_BAR_H + PANEL_PX_H) + LABEL_BAR_H : (r + 1)
            * (LABEL_BAR_H + PANEL_PX_H),
            c * PANEL_PX_W : (c + 1) * PANEL_PX_W,
        ]
        for r in range(2)
        for c in range(2)
    ]
    assert all(np.ptp(block) == 0 for block in blocks)
    means = [float(block.mean()) for block in blocks]
    assert means == sorted(means)
    assert means[0] < means[-1]


def test_the_streamed_colour_scale_matches_the_dense_percentiles(
    tmp_path: Path,
) -> None:
    values = np.random.default_rng(0).normal(size=(40, 1, 8, 10))

    summary = stream_panel_video(
        tmp_path / "scale.gif",
        time_indices=range(40),
        load_slabs=lambda t: values[t],
        panel_labels=["p"],
        tile_rows=1,
    )

    low, high = summary["panel_bounds"][0]
    dense = percentile_range(
        [values], LOW_PERCENTILE, HIGH_PERCENTILE, symmetric=False, cmap="viridis"
    )
    assert low == pytest.approx(dense.vmin, rel=0.02, abs=0.05)
    assert high == pytest.approx(dense.vmax, rel=0.02, abs=0.05)


def test_panels_have_a_colour_scale_each_by_default(tmp_path: Path) -> None:
    slabs = panels_of([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 10.0, 10.0, 10.0])

    summary = stream_panel_video(
        tmp_path / "own.gif",
        time_indices=range(1),
        load_slabs=lambda t: slabs,
        panel_labels=["a", "b"],
        tile_rows=1,
    )

    (_, high_a), (_, high_b) = summary["panel_bounds"]
    assert high_a < 2.0 < 5.0 < high_b


def test_panels_of_one_scale_group_read_the_same_value_as_the_same_colour(
    tmp_path: Path,
) -> None:
    """Panel a tops out at 5, panel b at 100: apart, 5 is white in a and near-black in
    b; in one group it is the one grey in both."""
    slabs = panels_of([0, 0, 0, 5, 5, 5], [0, 0, 5, 5, 100, 100])
    out = tmp_path / "shared.gif"

    summary = stream_panel_video(
        out,
        time_indices=range(1),
        load_slabs=lambda t: slabs,
        panel_labels=["a", "b"],
        tile_rows=1,
        scale_groups=[7, 7],
        grayscale=True,
    )

    panel_a, panel_b = np.split(iio.imread(out)[0, -PANEL_PX_H:, :, 0], 2, axis=1)
    assert summary["panel_bounds"][0] == summary["panel_bounds"][1]
    assert 0 < panel_a[0, 4 * UP] < 255
    assert panel_a[0, 4 * UP] == panel_b[0, 3 * UP]
    assert panel_b[0, 3 * UP] < panel_b[0, 4 * UP]


@pytest.mark.parametrize(
    "panel_symmetric", [[False, True], [True, False]], ids=["last", "first"]
)
def test_a_scale_group_is_symmetric_when_any_of_its_panels_is(
    tmp_path: Path, panel_symmetric: list[bool]
) -> None:
    slabs = panels_of(
        [1.0, 2.0, 1.0, 2.0, 1.0, 2.0], [-10.0, 3.0, -10.0, 3.0, 3.0, 3.0]
    )

    summary = stream_panel_video(
        tmp_path / "symmetric.gif",
        time_indices=range(1),
        load_slabs=lambda t: slabs,
        panel_labels=["a", "b"],
        tile_rows=1,
        scale_groups=[0, 0],
        panel_symmetric=panel_symmetric,
    )

    low, high = summary["panel_bounds"][0]
    assert summary["panel_bounds"][1] == (low, high)
    assert high > 0
    assert low == -high
    assert high == pytest.approx(10.0, rel=0.02)


def test_a_group_is_pooled_over_every_time_step(tmp_path: Path) -> None:
    levels = np.array([1.0, 2.0, 50.0])

    summary = stream_panel_video(
        tmp_path / "pooled.gif",
        time_indices=range(3),
        load_slabs=lambda t: panels_of([levels[t]] * PANEL_W, [0.0] * PANEL_W),
        panel_labels=["a", "b"],
        tile_rows=1,
        scale_groups=[0, 0],
    )

    assert summary["panel_bounds"][0][1] > 40.0


def test_a_frame_repeated_n_times_is_shown_n_times_as_long(tmp_path: Path) -> None:
    out = tmp_path / "repeat.gif"

    summary = stream_panel_video(
        out,
        time_indices=range(3),
        load_slabs=lambda t: panels_of([10.0 * t] * PANEL_W),
        panel_labels=["p"],
        tile_rows=1,
        fps=10,
        frame_repeat=4,
    )

    with Image.open(out) as gif:
        durations = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
    assert summary["n_frames"] == 3
    assert durations == [400, 400, 400]


def test_a_frame_is_shown_for_one_period_of_the_frame_rate(tmp_path: Path) -> None:
    out = tmp_path / "period.gif"

    stream_panel_video(
        out,
        time_indices=range(2),
        load_slabs=lambda t: panels_of([10.0 * t] * PANEL_W),
        panel_labels=["p"],
        tile_rows=1,
        fps=20,
    )

    with Image.open(out) as gif:
        durations = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
    assert durations == [50, 50]


def test_a_repeat_below_one_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frame_repeat"):
        stream_panel_video(
            tmp_path / "none.gif",
            time_indices=range(2),
            load_slabs=lambda t: panels_of([1.0] * PANEL_W),
            panel_labels=["p"],
            tile_rows=1,
            frame_repeat=0,
        )


def test_an_mp4_frame_is_padded_to_the_encoder_block_not_resampled(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two black cells then white: resampled 162 -> 176 wide, the edge moves right by
    several pixels; padded, it stays where the cells put it."""
    out = tmp_path / "padded.mp4"
    slab = panels_of([0.0, 0.0, 255.0, 255.0, 255.0, 255.0])

    with caplog.at_level(logging.WARNING):
        stream_panel_video(
            out,
            time_indices=range(2),
            load_slabs=lambda t: slab,
            panel_labels=["p"],
            tile_rows=1,
            fps=10,
            grayscale=True,
        )

    frame = iio.imread(out)[0]
    assert [side % 16 for side in frame.shape[:2]] == [0, 0]
    assert frame.shape[1] > PANEL_PX_W
    row = frame[-1, :, 0]
    assert abs(int(np.argmax(row > 128)) - 2 * UP) <= 1
    assert "macro_block_size" not in caplog.text


def test_a_gif_keeps_the_exact_frame_size(tmp_path: Path) -> None:
    out = tmp_path / "exact.gif"

    stream_panel_video(
        out,
        time_indices=range(1),
        load_slabs=lambda t: panels_of([1.0] * PANEL_W),
        panel_labels=["p"],
        tile_rows=1,
    )

    assert iio.imread(out).shape[1:3] == (LABEL_BAR_H + PANEL_PX_H, PANEL_PX_W)


# --- colour by meaning ------------------------------------------------------------------

GIF_COLOUR_TOLERANCE = 8.0


def colour_of(cmap: str, position: float) -> np.ndarray:
    """The RGB the named map has at ``position`` in ``[0, 1]``."""
    return 255.0 * np.asarray(colormaps[cmap](position)[:3])


def pixel(
    frames: np.ndarray, *, frame: int = 0, panel: int = 0, column: int
) -> np.ndarray:
    """The RGB of cell ``column`` of panel ``panel`` in the last row of a frame of side-
    by-side ``PANEL_W``-wide panels."""
    return frames[frame, -1, (panel * PANEL_W + column) * UP].astype(np.float64)


def encode(
    path: Path,
    frames: Sequence[np.ndarray],
    *,
    panel_symmetric: Sequence[bool | None] | None = None,
    cmap: str | None = None,
) -> np.ndarray:
    """The GIF ``stream_panel_video`` makes of ``frames`` (each ``(C, PANEL_H, W)``), as
    ``(frames, height, width, 3)``."""
    stream_panel_video(
        path,
        time_indices=range(len(frames)),
        load_slabs=lambda t: frames[t],
        panel_labels=[str(c) for c in range(frames[0].shape[0])],
        tile_rows=1,
        panel_symmetric=panel_symmetric,
        cmap=cmap,
    )
    return iio.imread(path)


SIGNED_ROW = [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0]
POSITIVE_ROW = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_a_signed_panel_draws_zero_as_the_neutral_colour_of_the_diverging_map(
    tmp_path: Path,
) -> None:
    frames = encode(
        tmp_path / "signed.gif", [panels_of(SIGNED_ROW)], panel_symmetric=[True]
    )

    np.testing.assert_allclose(
        pixel(frames, column=2), colour_of("RdBu_r", 0.5), atol=GIF_COLOUR_TOLERANCE
    )


def test_a_signed_panel_draws_negative_and_positive_in_opposite_hues(
    tmp_path: Path,
) -> None:
    frames = encode(
        tmp_path / "signed.gif", [panels_of(SIGNED_ROW)], panel_symmetric=[True]
    )

    negative, positive = pixel(frames, column=0), pixel(frames, column=5)
    assert negative[2] > negative[0] + 50
    assert positive[0] > positive[2] + 50


def test_a_positive_panel_is_drawn_on_the_sequential_map(tmp_path: Path) -> None:
    frames = encode(
        tmp_path / "positive.gif", [panels_of(POSITIVE_ROW)], panel_symmetric=[False]
    )

    np.testing.assert_allclose(
        pixel(frames, column=0), colour_of("viridis", 0.0), atol=GIF_COLOUR_TOLERANCE
    )
    np.testing.assert_allclose(
        pixel(frames, column=5), colour_of("viridis", 1.0), atol=GIF_COLOUR_TOLERANCE
    )


def test_two_panels_of_one_video_are_drawn_on_their_own_maps(tmp_path: Path) -> None:
    frames = encode(
        tmp_path / "two.gif",
        [panels_of(SIGNED_ROW, POSITIVE_ROW)],
        panel_symmetric=[True, False],
    )

    np.testing.assert_allclose(
        pixel(frames, panel=0, column=5),
        colour_of("RdBu_r", 1.0),
        atol=GIF_COLOUR_TOLERANCE,
    )
    np.testing.assert_allclose(
        pixel(frames, panel=1, column=5),
        colour_of("viridis", 1.0),
        atol=GIF_COLOUR_TOLERANCE,
    )


def test_an_explicit_map_is_used_for_every_panel(tmp_path: Path) -> None:
    frames = encode(
        tmp_path / "explicit.gif",
        [panels_of(SIGNED_ROW, POSITIVE_ROW)],
        panel_symmetric=[True, False],
        cmap="magma",
    )

    for panel in (0, 1):
        np.testing.assert_allclose(
            pixel(frames, panel=panel, column=5),
            colour_of("magma", 1.0),
            atol=GIF_COLOUR_TOLERANCE,
        )


def test_without_flags_every_panel_is_sequential(tmp_path: Path) -> None:
    frames = encode(tmp_path / "default.gif", [panels_of(POSITIVE_ROW)])

    np.testing.assert_allclose(
        pixel(frames, column=5), colour_of("viridis", 1.0), atol=GIF_COLOUR_TOLERANCE
    )


def test_a_panel_of_unknown_meaning_is_decided_by_the_whole_video_not_by_a_frame(
    tmp_path: Path,
) -> None:
    """Frame 0 alone is positive; the video straddles zero, so frame 0 is diverging."""
    early, late = panels_of([1.0] * PANEL_W), panels_of(SIGNED_ROW)

    summary_frames = encode(
        tmp_path / "later.gif", [early, late], panel_symmetric=[None]
    )

    np.testing.assert_allclose(
        pixel(summary_frames, frame=0, column=0),
        colour_of("RdBu_r", 1.0),
        atol=GIF_COLOUR_TOLERANCE,
    )
    np.testing.assert_allclose(
        pixel(summary_frames, frame=1, column=2),
        colour_of("RdBu_r", 0.5),
        atol=GIF_COLOUR_TOLERANCE,
    )


def test_a_panel_of_unknown_meaning_whose_video_stays_positive_is_sequential(
    tmp_path: Path,
) -> None:
    frames = encode(
        tmp_path / "unknown.gif",
        [panels_of(POSITIVE_ROW), panels_of(POSITIVE_ROW)],
        panel_symmetric=[None],
    )

    np.testing.assert_allclose(
        pixel(frames, column=5), colour_of("viridis", 1.0), atol=GIF_COLOUR_TOLERANCE
    )


@pytest.mark.parametrize(
    ("signed", "cmap", "position"),
    [
        pytest.param(True, "RdBu_r", 0.5, id="signed-neutral"),
        pytest.param(False, "viridis", 0.0, id="positive-lowest"),
    ],
)
def test_a_nan_is_the_neutral_colour_of_a_signed_panel_and_the_lowest_of_a_positive_one(
    tmp_path: Path, signed: bool, cmap: str, position: float
) -> None:
    row = [np.nan, np.nan, -1.0 if signed else 0.0, 0.5, 1.0, 1.0]

    frames = encode(tmp_path / "nan.gif", [panels_of(row)], panel_symmetric=[signed])

    np.testing.assert_allclose(
        pixel(frames, column=0), colour_of(cmap, position), atol=GIF_COLOUR_TOLERANCE
    )
