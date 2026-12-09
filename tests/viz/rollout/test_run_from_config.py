# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/viz/rollout/run_from_config.py`: the standalone visualize app over a rollout
file.

A real rollout, a real `PlotRolloutConfig`, and the files it leaves in the output
directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import imageio.v3 as iio
import numpy as np
import pytest
from neurde.config.components.plots import (
    FigureFormat,
    FigureOutputConfig,
    PlotRolloutConfig,
    PlotRolloutStaticConfig,
    PlotVideoConfig,
)
from neurde.logging.stdio import NeurdeProcessLog
from neurde.viz.figures.backends.base import get_backend
from neurde.viz.rollout.run_from_config import (
    render_forecast_videos,
    visualize_rollout,
    visualize_rollout_from_viz_run,
)
from PIL import Image
from tests.support.externals import (
    plotly_with_a_recorded_kaleido,
    plotly_without_a_browser,
    saved_figures,
)
from tests.support.figures import LineContents, panel_contents
from tests.support.rollout_files import write_forecast_rollout
from tests.support.standalone import compose_rollout_viz_config

MATPLOTLIB = get_backend("matplotlib")


def test_snapshot_mode_writes_one_figure_per_requested_time_index(
    lbm_2d: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(mode="snapshot", time_indices=[0, 2]),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "snapshot_ti0000.png",
        "snapshot_ti0002.png",
    ]


def test_the_static_options_of_the_config_reach_the_snapshot(
    sod_1d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figures = saved_figures(monkeypatch)

    visualize_rollout(
        sod_1d,
        rollout_cfg=PlotRolloutConfig(
            mode="snapshot",
            show_reference=False,
            static=PlotRolloutStaticConfig(y_scales={"pressure": "log"}),
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    scales = {
        p.title: p.y_scale
        for p in panel_contents(figures[-1])
        if isinstance(p, LineContents)
    }
    assert scales["Pressure"] == "log"
    assert scales["Density"] == "linear"


def test_a_single_snapshot_keeps_the_plain_name(sod_1d: Path, tmp_path: Path) -> None:
    visualize_rollout(
        sod_1d,
        rollout_cfg=PlotRolloutConfig(
            mode="snapshot",
            time_indices=[-1],
            static=PlotRolloutStaticConfig(layout="row"),
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.name for p in tmp_path.iterdir()] == ["snapshot.png"]


def test_video_mode_of_several_panels_writes_one_rollout_video(
    lbm_2d: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(mode="video", video=PlotVideoConfig(fps=10)),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.name for p in tmp_path.iterdir()] == ["rollout.mp4"]


def test_video_mode_of_one_field_is_named_after_it(
    lbm_2d: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(
            mode="video", fields=["density"], video=PlotVideoConfig(fps=10)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.name for p in tmp_path.iterdir()] == ["density.mp4"]


def test_video_mode_of_one_gradient_field_is_named_after_it(
    lbm_2d: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(
            mode="video", fields=["grad:density"], video=PlotVideoConfig(fps=10)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.name for p in tmp_path.iterdir()] == ["grad_density.mp4"]


def test_a_gradient_snapshot_of_a_two_dimensional_rollout_is_drawn(
    lbm_2d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    figures = saved_figures(monkeypatch)

    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(
            mode="snapshot", fields=["grad:density", "pressure"], time_indices=[0]
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.title for p in panel_contents(figures[-1])] == [
        r"$|\nabla \rho|$",
        "Pressure",
    ]


@pytest.mark.parametrize("mode", ["snapshot", "video"])
def test_a_field_the_rollout_does_not_record_is_refused_not_dropped(
    lbm_2d: Path, tmp_path: Path, mode: Literal["snapshot", "video"]
) -> None:
    with pytest.raises(ValueError, match="magnetic_field.*available"):
        visualize_rollout(
            lbm_2d,
            rollout_cfg=PlotRolloutConfig(mode=mode, fields=["magnetic_field"]),
            backend=MATPLOTLIB,
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_a_gradient_of_a_vector_field_is_refused_by_the_app(
    lbm_2d: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="'velocity' is a vector field"):
        visualize_rollout(
            lbm_2d,
            rollout_cfg=PlotRolloutConfig(mode="video", fields=["grad:velocity"]),
            backend=MATPLOTLIB,
            output_dir=tmp_path,
        )


def test_a_one_dimensional_snapshot_cannot_draw_a_gradient(
    sod_1d: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="1-D snapshot"):
        visualize_rollout(
            sod_1d,
            rollout_cfg=PlotRolloutConfig(mode="snapshot", fields=["grad:density"]),
            backend=MATPLOTLIB,
            output_dir=tmp_path,
        )


def test_a_one_dimensional_video_draws_a_gradient(sod_1d: Path, tmp_path: Path) -> None:
    visualize_rollout(
        sod_1d,
        rollout_cfg=PlotRolloutConfig(
            mode="video", fields=["grad:density"], video=PlotVideoConfig(fps=10)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert [p.name for p in tmp_path.iterdir()] == ["rollout.mp4"]


def test_video_mode_with_the_video_disabled_writes_nothing(
    lbm_2d: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(
            mode="video", video=PlotVideoConfig(enabled=False)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    assert list(tmp_path.iterdir()) == []


def test_a_rollout_that_cannot_be_read_raises_even_with_a_log(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        visualize_rollout(
            tmp_path / "missing.h5",
            rollout_cfg=PlotRolloutConfig(mode="snapshot"),
            backend=MATPLOTLIB,
            output_dir=tmp_path / "out",
            log=NeurdeProcessLog("neurde.visualize"),
        )


@pytest.mark.parametrize("rollout", ["lbm_2d", "sod_1d"])
def test_a_rollout_video_lasts_the_duration_asked_for(
    rollout: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    visualize_rollout(
        request.getfixturevalue(rollout),
        rollout_cfg=PlotRolloutConfig(
            fields=["density"], video=PlotVideoConfig(fps=10, duration_s=3.0)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path,
    )

    (video,) = tmp_path.glob("*.mp4")
    assert iio.imread(video).shape[0] == 30


@pytest.fixture
def forecast(tmp_path: Path) -> Path:
    """A paired forecast of two fields on a 12 x 8 grid, three horizons."""
    series = np.arange(3.0)[None, None, :, None, None] * np.ones((1, 1, 3, 12, 8))
    return write_forecast_rollout(
        tmp_path,
        pred={"density": series, "pressure": series},
        target={"density": series + 1, "pressure": series + 1},
        name="forecast_t0-4.h5",
    )


def test_a_paired_forecast_file_is_rendered_as_a_video_named_after_the_file(
    forecast: Path, tmp_path: Path
) -> None:
    out = tmp_path / "plots"

    visualize_rollout(
        forecast,
        rollout_cfg=PlotRolloutConfig(video=PlotVideoConfig(fps=10)),
        backend=MATPLOTLIB,
        output_dir=out,
    )

    assert [p.name for p in out.iterdir()] == ["forecast_t0-4.mp4"]
    assert iio.imread(out / "forecast_t0-4.mp4").shape[0] == 3


@pytest.mark.parametrize(
    ("duration_s", "frames"),
    [pytest.param(None, 3, id="unstretched"), pytest.param(6.0, 60, id="stretched")],
)
def test_the_video_duration_repeats_frames_until_it_is_reached(
    forecast: Path, tmp_path: Path, duration_s: float | None, frames: int
) -> None:
    visualize_rollout(
        forecast,
        rollout_cfg=PlotRolloutConfig(
            video=PlotVideoConfig(fps=10, duration_s=duration_s)
        ),
        backend=MATPLOTLIB,
        output_dir=tmp_path / "plots",
    )

    assert iio.imread(tmp_path / "plots" / "forecast_t0-4.mp4").shape[0] == frames


def test_a_paired_forecast_with_the_video_disabled_writes_nothing(
    forecast: Path, tmp_path: Path
) -> None:
    visualize_rollout(
        forecast,
        rollout_cfg=PlotRolloutConfig(video=PlotVideoConfig(enabled=False)),
        backend=MATPLOTLIB,
        output_dir=tmp_path / "plots",
    )

    assert list((tmp_path / "plots").iterdir()) == []


def test_a_paired_forecast_has_no_snapshot_mode(forecast: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="renders as a video"):
        visualize_rollout(
            forecast,
            rollout_cfg=PlotRolloutConfig(mode="snapshot"),
            backend=MATPLOTLIB,
            output_dir=tmp_path / "plots",
        )


def test_the_snapshot_backend_of_the_visualize_config_is_matplotlib_by_default(
    lbm_2d: Path, tmp_path: Path
) -> None:
    run_cfg = compose_rollout_viz_config(
        [
            f"task.input_file={lbm_2d}",
            f"task.output_dir={tmp_path}",
            "rollout_plots=snapshot",
        ]
    )

    visualize_rollout_from_viz_run(run_cfg, lbm_2d)

    assert (
        Image.open(tmp_path / "snapshot.png").info["Software"].startswith("Matplotlib")
    )


def test_rollout_plots_backend_type_selects_the_backend_that_draws_the_snapshot(
    lbm_2d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the browser Kaleido drives made to fail, a plotly snapshot reports the
    failed export: the snapshot went through the plotly backend."""
    plotly_without_a_browser(monkeypatch)
    run_cfg = compose_rollout_viz_config(
        [
            f"task.input_file={lbm_2d}",
            f"task.output_dir={tmp_path}",
            "rollout_plots=snapshot",
            "rollout_plots.backend=plotly",
        ]
    )

    with pytest.raises(RuntimeError, match="Plotly could not write a static image"):
        visualize_rollout_from_viz_run(run_cfg, lbm_2d)

    assert list(tmp_path.glob("*.png")) == []


@pytest.mark.parametrize("fmt", ["png", "jpg", "svg", "pdf"])
def test_the_output_format_of_the_visualize_config_names_the_snapshot_file(
    fmt: FigureFormat, lbm_2d: Path, tmp_path: Path
) -> None:
    run_cfg = compose_rollout_viz_config(
        [
            f"task.input_file={lbm_2d}",
            f"task.output_dir={tmp_path}",
            "rollout_plots=snapshot",
            f"rollout_plots.output.format={fmt}",
        ]
    )

    visualize_rollout_from_viz_run(run_cfg, lbm_2d)

    assert [p.name for p in tmp_path.iterdir()] == [f"snapshot.{fmt}"]


def test_the_dpi_of_the_visualize_config_sets_the_resolution_of_the_snapshot(
    lbm_2d: Path, tmp_path: Path
) -> None:
    for dpi in (50, 100):
        run_cfg = compose_rollout_viz_config(
            [
                f"task.input_file={lbm_2d}",
                f"task.output_dir={tmp_path / str(dpi)}",
                "rollout_plots=snapshot",
                f"rollout_plots.output.dpi={dpi}",
            ]
        )
        visualize_rollout_from_viz_run(run_cfg, lbm_2d)

    widths = [
        Image.open(tmp_path / str(dpi) / "snapshot.png").width for dpi in (50, 100)
    ]
    assert widths[1] == pytest.approx(2 * widths[0], rel=0.03)


def test_every_snapshot_of_a_run_shares_one_plotly_browser(
    lbm_2d: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)

    visualize_rollout(
        lbm_2d,
        rollout_cfg=PlotRolloutConfig(mode="snapshot", time_indices=[0, 1, 2]),
        backend=get_backend("plotly", FigureOutputConfig(format="svg")),
        output_dir=tmp_path,
    )

    assert [event for event, _ in calls.events] == [
        "start",
        "image",
        "image",
        "image",
        "stop",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "snapshot_ti0000.svg",
        "snapshot_ti0001.svg",
        "snapshot_ti0002.svg",
    ]


# ---- the videos of a run's forecast files ----------------------------------------


def forecast_file(directory: Path, name: str, grid: tuple[int, ...]) -> Path:
    """A paired forecast file of a constant density on ``grid``, three horizons."""
    return write_forecast_rollout(
        directory,
        pred={"density": np.ones((1, 1, 3, *grid))},
        name=name,
    )


def render_videos(files: list[Path], plot_dir: Path) -> None:
    render_forecast_videos(
        files,
        video=PlotVideoConfig(fps=10),
        backend=get_backend("matplotlib"),
        plot_dir=plot_dir,
        logger=NeurdeProcessLog("neurde.tests.eval"),
    )


def test_a_three_dimensional_forecast_gets_no_video_and_the_run_warns_about_paraview_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two 3-D files and one 2-D: one warning for the run, and only the 2-D file has a
    video."""
    files = [
        forecast_file(tmp_path, "forecast_t0-0.h5", (4, 4, 4)),
        forecast_file(tmp_path, "forecast_t0-1.h5", (6, 4)),
        forecast_file(tmp_path, "forecast_t0-2.h5", (4, 4, 4)),
    ]

    with caplog.at_level(logging.WARNING):
        render_videos(files, tmp_path / "plots")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "ParaView" in warnings[0].getMessage()
    assert "docs/utils/io.qmd" in warnings[0].getMessage()
    assert sorted(p.name for p in (tmp_path / "plots" / "video").iterdir()) == [
        "forecast_t0-1.mp4"
    ]


def test_a_forecast_of_two_dimensions_is_rendered_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file = forecast_file(tmp_path, "forecast_t0-0.h5", (6, 4))

    with caplog.at_level(logging.WARNING):
        render_videos([file], tmp_path / "plots")

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert (tmp_path / "plots" / "video" / "forecast_t0-0.mp4").stat().st_size > 0
