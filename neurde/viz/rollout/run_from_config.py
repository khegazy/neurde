# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The config-driven rollout visualization of the standalone visualize app.

``visualize_rollout`` reads a ``PlotRolloutConfig`` and renders snapshots or a video from a
grouped rollout file, or the comparison video of a paired forecast file. The other functions
adapt it to the slim visualize config and to the forecast files of the eval.

The file is separate because ``neurde.apps.visualize`` and the eval import it. It is the one place
that picks a snapshot, a video or a forecast video from the config. So ``snapshot``, ``video``
and ``forecast`` need not know the config.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from neurde.config.components.plots import PlotRolloutConfig, PlotVideoConfig
from neurde.config.rollout_viz_models import RolloutVizRunConfig
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.io.rollout.read.paired import PairedRolloutReader
from neurde.io.rollout.read.paths import infer_layout_profile
from neurde.logging.stdio import NeurdeProcessLog
from neurde.viz.figures.backends.base import Backend, get_backend
from neurde.viz.rollout.context import load_rollout_context, resolve_plottable_fields
from neurde.viz.rollout.forecast import forecast_time_indices, render_forecast_video
from neurde.viz.rollout.snapshot import render_snapshot, snapshot_output_path
from neurde.viz.rollout.video import render_video, video_time_indices
from neurde.viz.video import VideoEncodeProgress


def _is_paired_forecast(rollout_path: Path | str) -> bool:
    handle = open_rollout_file(Path(rollout_path))
    try:
        return infer_layout_profile(handle) == "paired"
    finally:
        handle.close()


def _frame_repeat(n_frames: int, video_cfg: PlotVideoConfig) -> int:
    """Return the repeats of a frame that reach ``duration_s``, or 1 if unset."""
    if video_cfg.duration_s is None:
        return 1
    return max(1, round(video_cfg.fps * video_cfg.duration_s) // n_frames)


def _visualize_forecast(
    rollout_path: Path | str,
    *,
    rollout_cfg: PlotRolloutConfig,
    out_dir: Path,
    log: NeurdeProcessLog | None,
) -> None:
    """Render a paired forecast file as ``<file stem>.mp4`` in ``out_dir``."""
    if rollout_cfg.mode != "video":
        raise ValueError(
            f"{rollout_path} is a paired forecast file, which renders as a video, "
            f"not as mode={rollout_cfg.mode!r}"
        )
    video_cfg = rollout_cfg.video
    if video_cfg is None or not video_cfg.enabled:
        return
    out_path = out_dir / f"{Path(rollout_path).stem}.mp4"
    with PairedRolloutReader.open(Path(rollout_path)) as reader:
        n_frames = len(forecast_time_indices(reader, rollout_cfg.stride))
        progress = VideoEncodeProgress.create(
            log, n_frames=n_frames, every_n=rollout_cfg.progress_every_n
        )
        if log is not None:
            log.info(
                "[rollout viz] rendering %d forecast frames (n_times=%d stride=%d) "
                "-> %s",
                n_frames,
                reader.meta().n_times,
                rollout_cfg.stride,
                out_path,
            )
        shape = render_forecast_video(
            reader,
            out_path,
            fields=rollout_cfg.fields,
            fps=video_cfg.fps,
            stride=rollout_cfg.stride,
            frame_repeat=_frame_repeat(n_frames, video_cfg),
            tile_rows=rollout_cfg.tile_rows,
            cmap=video_cfg.cmap,
            grayscale=video_cfg.grayscale,
            symmetric=video_cfg.symmetric,
            progress=progress,
        )
    if log is not None:
        log.info("[rollout viz] wrote %s (%s)", out_path, shape)


def visualize_rollout(
    rollout_path: Path | str,
    *,
    rollout_cfg: PlotRolloutConfig,
    backend: Backend,
    output_dir: Path | None = None,
    log: NeurdeProcessLog | None = None,
) -> None:
    """
    Render rollout snapshots or videos from a grouped rollout file.

    A snapshot goes through *backend*. It is written as ``snapshot.<format>``, in the format of
    ``backend.output``. A video draws its own frames and ignores *backend*. A paired forecast file
    renders as the comparison video of ``neurde.viz.rollout.forecast``.

    Args:
        rollout_path: The rollout file.
        rollout_cfg: The mode, the fields, the time indices and the video settings.
        backend: The figure backend for snapshots.
        output_dir: The directory for the output. ``None`` is the current directory. The
            function creates it.
        log: The log for progress messages. ``None`` logs nothing.

    Raises:
        ValueError: If a 1-D snapshot requests a gradient field.
    """
    out_dir = Path(output_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    if _is_paired_forecast(rollout_path):
        _visualize_forecast(
            rollout_path, rollout_cfg=rollout_cfg, out_dir=out_dir, log=log
        )
        return

    with GroupedRolloutReader.open(rollout_path) as reader:
        ctx = load_rollout_context(reader)
        fields = resolve_plottable_fields(
            rollout_cfg.fields,
            dimension=ctx.dimension,
            observable_names=ctx.observable_names,
            reader=reader,
            discretization=ctx.discretization,
        )
        if rollout_cfg.mode == "snapshot":
            if ctx.dimension == 1 and any(p.derivative is not None for p in fields):
                raise ValueError(
                    "a 1-D snapshot draws the primitive fields; draw a gradient "
                    f"{[p.name for p in fields if p.derivative is not None]} as a "
                    "1-D video or a 2-D snapshot"
                )
            with backend.session():
                for t_idx in rollout_cfg.time_indices:
                    save_path = snapshot_output_path(
                        backend.output.path(out_dir, "snapshot"),
                        time_index=t_idx,
                        n_outputs=len(rollout_cfg.time_indices),
                    )
                    render_snapshot(
                        reader,
                        time_index=t_idx,
                        save_path=save_path,
                        backend=backend,
                        static=rollout_cfg.static,
                        show_reference=rollout_cfg.show_reference,
                        # 1D snapshots render the full snapshot dict; fields filter
                        # 2D only.
                        fields=fields if ctx.dimension == 2 else None,
                    )
                    if log is not None:
                        log.info("[rollout viz] wrote %s", save_path)
            return

        video_cfg = rollout_cfg.video
        if video_cfg is None or not video_cfg.enabled:
            return
        if ctx.dimension == 1:
            out_path = out_dir / "rollout.mp4"
        elif len(fields) == 1:
            panel = fields[0]
            stem = panel.name if panel.channel == 0 else f"{panel.name}_{panel.channel}"
            out_path = out_dir / f"{stem}.mp4"
        else:
            out_path = out_dir / "rollout.mp4"
        n_frames = len(video_time_indices(reader, rollout_cfg.stride))
        progress = VideoEncodeProgress.create(
            log,
            n_frames=n_frames,
            every_n=rollout_cfg.progress_every_n,
        )
        if log is not None:
            log.info(
                "[rollout viz] rendering %d frames (n_times=%d stride=%d) "
                "fields=%s -> %s",
                n_frames,
                ctx.n_times,
                rollout_cfg.stride,
                fields,
                out_path,
            )
        meta = render_video(
            reader,
            ctx,
            out_path,
            fields=fields,
            fps=video_cfg.fps,
            stride=rollout_cfg.stride,
            frame_repeat=_frame_repeat(n_frames, video_cfg),
            tile_rows=rollout_cfg.tile_rows,
            cmap=video_cfg.cmap,
            symmetric=video_cfg.symmetric,
            grayscale=video_cfg.grayscale,
            show_reference=rollout_cfg.show_reference,
            progress=progress,
        )
        if log is not None:
            log.info("[rollout viz] wrote %s (%s)", out_path, meta.get("shape"))


def visualize_rollout_from_viz_run(
    run_cfg: RolloutVizRunConfig,
    rollout_path: Path | str,
    log: NeurdeProcessLog | None = None,
) -> None:
    """
    Render the rollout visualization from the slim standalone visualize config.

    The output directory is ``run_cfg.task.output_dir``, or ``plots`` under ``paths.run_dir`` (the
    current directory when the run has none).

    Args:
        run_cfg: The config of the visualize run.
        rollout_path: The rollout file.
        log: The log for progress messages. ``None`` logs nothing.
    """
    output_dir = (
        Path(run_cfg.task.output_dir)
        if run_cfg.task.output_dir
        else Path(run_cfg.paths.run_dir or ".") / "plots"
    )
    visualize_rollout(
        rollout_path,
        rollout_cfg=run_cfg.rollout_plots.rollout,
        backend=get_backend(
            run_cfg.rollout_plots.backend, run_cfg.rollout_plots.output
        ),
        output_dir=output_dir,
        log=log,
    )


def render_forecast_videos(
    files: Sequence[Path],
    *,
    video: PlotVideoConfig,
    backend: Backend,
    plot_dir: Path,
    logger: NeurdeProcessLog,
) -> None:
    """
    Render the video of each paired forecast file of *files* into ``plot_dir/video``.

    A 3-D forecast gets no video. 3-D visualisation is left to ParaView (the ParaView section of
    ``docs/utils/io.qmd``). The run says so once, names how many files it skipped, and renders the
    others.

    Args:
        files: The paired forecast files.
        video: The video settings.
        backend: The figure backend. The videos ignore it.
        plot_dir: The directory that holds the ``video`` directory.
        logger: The log for progress messages and the warning about skipped files.
    """
    skipped: list[Path] = []
    for path in files:
        with PairedRolloutReader.open(path) as reader:
            dimension = reader.meta().dimension
        if dimension == 3:
            skipped.append(path)
            continue
        visualize_rollout(
            path,
            rollout_cfg=PlotRolloutConfig(video=video),
            backend=backend,
            output_dir=plot_dir / "video",
            log=logger,
        )
    if skipped:
        logger.warning(
            "No forecast video for the %d 3-D forecast file(s) such as %s: "
            "3-D visualisation is left to ParaView (see the ParaView section of "
            "docs/utils/io.qmd).",
            len(skipped),
            skipped[0],
        )
