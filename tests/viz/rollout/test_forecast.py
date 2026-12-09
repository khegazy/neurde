# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/viz/rollout/forecast.py`: the comparison video of a paired forecast file.

The files are written by the production paired writer (`write_forecast_rollout`); the
video is read back as a GIF (it keeps every pixel and the duration of each frame) in
grayscale, so a colour is a number: a panel's value is the scale position of its cell.
The slabs are ``NX`` wide (as wide as a panel is drawn without an upscale) and ``NY``
tall, a frame has a header bar of ``LABEL_BAR_H`` rows over a label bar of as many above
each row of panels, and the panels of a field channel are laid out
``pred | target | target-pred``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from matplotlib import colormaps
from neurde.io.rollout.read.paired import PairedRolloutReader
from neurde.viz.rollout.forecast import render_forecast_video
from neurde.viz.video import LABEL_BAR_PX, panel_upscale
from PIL import Image, ImageSequence
from tests.support.rollout_files import write_forecast_rollout
from tests.support.videos import ink_extents

NX, NY = 160, 8
STEPS = (1, 5, 10)
LABEL_BAR_H = LABEL_BAR_PX
FPS = 10


def zeros(channels: int = 1) -> np.ndarray:
    """A ``(1, C, horizons, NX, NY)`` series of zeros."""
    return np.zeros((1, channels, len(STEPS), NX, NY))


def render_gif(
    path: Path,
    tmp_path: Path,
    *,
    fields: Sequence[str] | None = None,
    stride: int = 1,
    frame_repeat: int = 1,
    grayscale: bool = True,
) -> tuple[Path, tuple[int, ...]]:
    out = tmp_path / f"{path.stem}.gif"
    with PairedRolloutReader.open(path) as reader:
        shape = render_forecast_video(
            reader,
            out,
            fields=fields,
            fps=FPS,
            stride=stride,
            frame_repeat=frame_repeat,
            grayscale=grayscale,
        )
    return out, shape


def durations_of(gif_path: Path) -> list[int]:
    with Image.open(gif_path) as gif:
        return [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]


def panel(frame: np.ndarray, *, row: int = 0, col: int = 0) -> np.ndarray:
    """The ``(NY, NX)`` grey values of panel ``(row, col)`` of a frame."""
    top = LABEL_BAR_H + row * (LABEL_BAR_H + NY) + LABEL_BAR_H
    return frame[top : top + NY, col * NX : (col + 1) * NX, 0]


def cell(
    frame: np.ndarray, *, row: int = 0, col: int = 0, y: int = 0, x: int = 0
) -> np.ndarray:
    """The RGB of cell ``(y, x)`` (``y`` counted from the top) of panel ``(row,
    col)``."""
    top = LABEL_BAR_H + row * (LABEL_BAR_H + NY) + LABEL_BAR_H
    return frame[top + y, col * NX + x].astype(np.float64)


def colour_of(cmap: str, position: float) -> np.ndarray:
    return 255.0 * np.asarray(colormaps[cmap](position)[:3])


def label_bars(gif_path: Path) -> np.ndarray:
    """The header bar of every frame."""
    return iio.imread(gif_path)[:, :LABEL_BAR_H]


@pytest.mark.parametrize(
    ("stride", "repeat", "frames"),
    [
        pytest.param(1, 1, 3, id="one-per-horizon"),
        pytest.param(2, 1, 2, id="strided"),
        pytest.param(1, 4, 3, id="repeated"),
    ],
)
def test_a_frame_is_written_per_recorded_horizon_and_shown_as_often_as_repeated(
    tmp_path: Path, stride: int, repeat: int, frames: int
) -> None:
    pred = zeros()
    for t in range(len(STEPS)):
        pred[0, 0, t] = 10.0 * t
    path = write_forecast_rollout(tmp_path, pred={"density": pred})

    out, shape = render_gif(path, tmp_path, stride=stride, frame_repeat=repeat)

    assert shape[0] == frames
    assert durations_of(out) == [1000 // FPS * repeat] * frames


def test_each_field_channel_has_a_prediction_a_target_and_a_difference_panel(
    tmp_path: Path,
) -> None:
    path = write_forecast_rollout(
        tmp_path,
        pred={"density": zeros(), "velocity": zeros(2)},
        target={"density": zeros(), "velocity": zeros(2)},
    )

    out, shape = render_gif(path, tmp_path)

    assert shape == (3, 3 * 3, NY, NX)
    assert iio.imread(out).shape[1:3] == (
        LABEL_BAR_H + 3 * (LABEL_BAR_H + NY),
        3 * NX,
    )


def test_a_forecast_without_targets_has_only_prediction_panels(tmp_path: Path) -> None:
    path = write_forecast_rollout(
        tmp_path, pred={"density": zeros(), "velocity": zeros(2)}
    )

    _, shape = render_gif(path, tmp_path)

    assert shape == (3, 3, NY, NX)


def test_the_fields_asked_for_are_the_ones_drawn(tmp_path: Path) -> None:
    path = write_forecast_rollout(
        tmp_path,
        pred={"density": zeros(), "velocity": zeros(2)},
        target={"density": zeros(), "velocity": zeros(2)},
    )

    _, shape = render_gif(path, tmp_path, fields=["density"])

    assert shape == (3, 3, NY, NX)


def test_a_field_that_is_not_on_the_grid_is_left_out(tmp_path: Path) -> None:
    """An isothermal run stores its temperature as a ``(1, 1)`` slab."""
    path = write_forecast_rollout(
        tmp_path,
        pred={"density": zeros(), "temperature": np.zeros((1, 1, len(STEPS), 1, 1))},
        target={"density": zeros()},
    )

    _, shape = render_gif(path, tmp_path)

    assert shape == (3, 3, NY, NX)


def test_a_three_dimensional_forecast_is_refused(tmp_path: Path) -> None:
    path = write_forecast_rollout(
        tmp_path, pred={"density": np.zeros((1, 1, len(STEPS), 4, 4, 4))}
    )

    with pytest.raises(ValueError, match="1-D or 2-D") as refused:
        render_gif(path, tmp_path)

    assert "ParaView" in str(refused.value)
    assert "docs/utils/io.qmd" in str(refused.value)


def test_prediction_and_target_of_a_channel_share_one_colour_scale(
    tmp_path: Path,
) -> None:
    """
    Both panels hold 40 at column 3; the target reaches 100 and the prediction does not.

    On a scale of their own the prediction would be white there and the target grey.
    """
    pred, target = zeros(), zeros()
    pred[0, 0, :, 3] = 40.0
    target[0, 0, :, 3] = 40.0
    target[0, 0, :, NX // 2 :] = 100.0
    path = write_forecast_rollout(
        tmp_path, pred={"density": pred}, target={"density": target}
    )

    out, _ = render_gif(path, tmp_path)

    frame = iio.imread(out)[0]
    pred_cell = panel(frame, col=0)[0, 3]
    target_cell = panel(frame, col=1)[0, 3]
    assert 0 < pred_cell < 255
    assert pred_cell == target_cell
    assert panel(frame, col=1)[0, NX - 1] == 255


def test_the_difference_is_target_minus_prediction_on_a_scale_symmetric_about_zero(
    tmp_path: Path,
) -> None:
    pred, target = zeros(), zeros()
    target[0, 0, :, : NX // 3] = 4.0
    target[0, 0, :, 2 * NX // 3 :] = -4.0
    path = write_forecast_rollout(
        tmp_path, pred={"density": pred}, target={"density": target}
    )

    out, _ = render_gif(path, tmp_path)

    difference = panel(iio.imread(out)[0], col=2)
    assert difference[0, 0] >= 250
    assert difference[0, NX // 2] == pytest.approx(127.5, abs=1)
    assert difference[0, NX - 1] <= 5


def test_the_difference_is_diverging_while_a_positive_field_is_sequential(
    tmp_path: Path,
) -> None:
    pred, target = zeros(), zeros()
    target[0, 0, :, : NX // 3] = 4.0
    target[0, 0, :, 2 * NX // 3 :] = -4.0
    path = write_forecast_rollout(
        tmp_path, pred={"density": pred}, target={"density": target}
    )

    out, _ = render_gif(path, tmp_path, grayscale=False)

    frame = iio.imread(out)[0]
    tol = 8.0
    np.testing.assert_allclose(
        cell(frame, col=1, x=0), colour_of("viridis", 1.0), atol=tol
    )
    np.testing.assert_allclose(
        cell(frame, col=1, x=NX - 1), colour_of("viridis", 0.0), atol=tol
    )
    np.testing.assert_allclose(
        cell(frame, col=2, x=0), colour_of("RdBu_r", 1.0), atol=tol
    )
    np.testing.assert_allclose(
        cell(frame, col=2, x=NX // 2), colour_of("RdBu_r", 0.5), atol=tol
    )
    np.testing.assert_allclose(
        cell(frame, col=2, x=NX - 1), colour_of("RdBu_r", 0.0), atol=tol
    )


def test_a_signed_field_is_diverging_in_its_prediction_too(tmp_path: Path) -> None:
    pred = zeros(channels=2)
    pred[0, :, :, : NX // 3] = -1.0
    pred[0, :, :, 2 * NX // 3 :] = 1.0
    path = write_forecast_rollout(tmp_path, pred={"velocity": pred})

    out, _ = render_gif(path, tmp_path, grayscale=False)

    frame = iio.imread(out)[0]
    np.testing.assert_allclose(
        cell(frame, x=NX // 2), colour_of("RdBu_r", 0.5), atol=8.0
    )
    np.testing.assert_allclose(
        cell(frame, x=NX - 1), colour_of("RdBu_r", 1.0), atol=8.0
    )


def test_an_explicit_map_colours_every_panel_of_a_forecast(tmp_path: Path) -> None:
    pred, target = zeros(), zeros()
    target[0, 0, :, 2 * NX // 3 :] = 4.0
    path = write_forecast_rollout(
        tmp_path, pred={"density": pred}, target={"density": target}
    )
    out = tmp_path / "magma.gif"

    with PairedRolloutReader.open(path) as reader:
        render_forecast_video(reader, out, fps=FPS, cmap="magma")

    frame = iio.imread(out)[0]
    for col in (1, 2):
        np.testing.assert_allclose(
            cell(frame, col=col, x=NX - 1), colour_of("magma", 1.0), atol=8.0
        )


def test_a_cell_at_high_y_is_drawn_at_the_top_of_its_panel(tmp_path: Path) -> None:
    pred = zeros()
    pred[0, 0, :, 2, NY - 1] = 1.0
    path = write_forecast_rollout(tmp_path, pred={"density": pred})

    out, _ = render_gif(path, tmp_path)

    density = panel(iio.imread(out)[0])
    assert density[0, 2] == 255
    assert density[1:, 2].max() == 0
    assert density[:, 3:].max() == 0


def test_an_open_loop_horizon_has_blank_target_and_difference_panels(
    tmp_path: Path,
) -> None:
    """Horizon 10 is past the eval dataset: its target is stored as NaN."""
    pred = zeros()
    pred[0, 0] = np.arange(NX)[:, None]
    target = pred + 1.0
    target[0, 0, 2] = np.nan
    path = write_forecast_rollout(
        tmp_path, pred={"density": pred}, target={"density": target}
    )

    out, shape = render_gif(path, tmp_path)

    frames = iio.imread(out)
    assert shape[0] == 3
    assert np.ptp(panel(frames[0], col=1)) > 0
    assert np.ptp(panel(frames[2], col=0)) > 0
    assert np.ptp(panel(frames[2], col=1)) == 0
    assert panel(frames[2], col=1)[0, 0] == 0
    assert np.ptp(panel(frames[2], col=2)) == 0
    assert panel(frames[2], col=2)[0, 0] == pytest.approx(127.5, abs=1)


def test_every_frame_is_labelled_with_its_horizon(tmp_path: Path) -> None:
    path = write_forecast_rollout(
        tmp_path, pred={"density": zeros()}, target={"density": zeros()}
    )

    out, _ = render_gif(path, tmp_path)

    bars = label_bars(out)
    assert bars.shape[0] == 3
    assert not np.array_equal(bars[0], bars[1])
    assert not np.array_equal(bars[1], bars[2])


def test_the_label_names_the_record_step_not_the_frame_number(tmp_path: Path) -> None:
    first = write_forecast_rollout(
        tmp_path, pred={"density": zeros()}, steps=(1, 5, 10), name="a.h5"
    )
    second = write_forecast_rollout(
        tmp_path, pred={"density": zeros()}, steps=(2, 6, 11), name="b.h5"
    )

    bars_first = label_bars(render_gif(first, tmp_path)[0])
    bars_second = label_bars(render_gif(second, tmp_path)[0])

    assert not np.array_equal(bars_first[0], bars_second[0])


def test_a_recorded_clock_is_part_of_the_label(tmp_path: Path) -> None:
    plain = write_forecast_rollout(tmp_path, pred={"density": zeros()}, name="plain.h5")
    clocked = write_forecast_rollout(
        tmp_path,
        pred={"density": zeros()},
        clocks={"time": np.array([0.5, 2.5, 5.0])},
        name="clocked.h5",
    )

    assert not np.array_equal(
        label_bars(render_gif(plain, tmp_path)[0]),
        label_bars(render_gif(clocked, tmp_path)[0]),
    )


@pytest.mark.parametrize("grid", [48, 64, 256])
def test_the_real_labels_of_a_forecast_fit_their_panels_at_any_grid_size(
    tmp_path: Path, grid: int
) -> None:
    """The video of a 48 x 48 eval clipped ``density target-pred dt=5  t_conv=...`` in a
    bar as wide as one panel: the header now holds the frame label and each panel keeps
    ``<field> <role>`` inside its own cell."""
    ramp = np.broadcast_to(
        np.arange(grid, dtype=np.float64)[:, None], (1, 1, len(STEPS), grid, grid)
    )
    path = write_forecast_rollout(
        tmp_path,
        pred={"density": ramp + 1.0},
        target={"density": ramp},
        clocks={"time_convection": np.array([0.1234, 0.5, 1.0])},
    )

    out, shape = render_gif(path, tmp_path)

    frames = iio.imread(out)
    cell_px = grid * panel_upscale(grid, 3)
    assert shape == (3, 3, grid, grid)
    assert frames.shape[2] == 3 * cell_px
    for frame in frames:
        bar = frame[LABEL_BAR_H : 2 * LABEL_BAR_H]
        for extent in ink_extents(bar, 3):
            assert extent is not None
            assert extent[0] >= 2
            assert extent[1] <= cell_px - 3
        (header,) = ink_extents(frame[:LABEL_BAR_H], 1)
        assert header is not None
        assert header[0] >= 2
        assert header[1] <= frame.shape[1] - 3
    np.testing.assert_array_equal(
        frames[0, LABEL_BAR_H : 2 * LABEL_BAR_H],
        frames[1, LABEL_BAR_H : 2 * LABEL_BAR_H],
    )


def line_forecast(directory: Path, *, with_target: bool) -> Path:
    pred = np.zeros((1, 1, len(STEPS), NX))
    pred[0, 0] = np.arange(len(STEPS))[:, None] * np.linspace(0.0, 1.0, NX)
    return write_forecast_rollout(
        directory,
        pred={"density": pred},
        target={"density": pred + 0.5} if with_target else None,
    )


def test_a_one_dimensional_forecast_is_a_line_video_with_a_frame_per_horizon(
    tmp_path: Path,
) -> None:
    out, shape = render_gif(line_forecast(tmp_path, with_target=True), tmp_path)

    assert shape[0] == 3
    assert iio.imread(out).shape[0] == 3


def test_a_one_dimensional_forecast_draws_its_target_as_a_second_line(
    tmp_path: Path,
) -> None:
    both, _ = render_gif(
        line_forecast(tmp_path / "both", with_target=True), tmp_path / "both"
    )
    alone, _ = render_gif(
        line_forecast(tmp_path / "alone", with_target=False), tmp_path / "alone"
    )

    assert not np.array_equal(iio.imread(both)[0], iio.imread(alone)[0])


def test_the_legend_of_a_one_dimensional_forecast_is_prediction_and_target(
    tmp_path: Path, legends: list[list[object]]
) -> None:
    render_gif(line_forecast(tmp_path, with_target=True), tmp_path)

    assert legends == [["Target", "Prediction"]]


@pytest.mark.parametrize("forecast", ["line", "map"])
def test_a_gradient_field_is_refused_for_a_forecast(
    tmp_path: Path, forecast: str
) -> None:
    if forecast == "line":
        path = line_forecast(tmp_path, with_target=True)
    else:
        path = write_forecast_rollout(
            tmp_path, pred={"density": zeros()}, target={"density": zeros()}
        )

    with pytest.raises(ValueError, match="gradient fields") as refused:
        render_gif(path, tmp_path, fields=["grad:density"])

    assert "grad_density" in str(refused.value)


def test_a_forecast_field_the_file_does_not_hold_is_refused_with_what_it_holds(
    tmp_path: Path,
) -> None:
    path = write_forecast_rollout(tmp_path, pred={"density": zeros()})

    with pytest.raises(ValueError, match="available: \\['density'\\]"):
        render_gif(path, tmp_path, fields=["pressure"])
