# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the plotting configs of the ``plots/`` and ``rollout_plots/`` config groups.

The training, simulation and visualization code read these models, and run_models and
the rollout visualization models embed them. They are separate for that reason.
``PlotsConfig`` is also exported by :mod:`neurde.config`.

The ``plots/`` group unifies all visualization settings:

- ``backend``: the plotting library (matplotlib or plotly).
- ``output``: the file format and resolution of every static figure.
- ``training``: the component-pretrain pred, target and error snapshots and the
  correlation matrices.
- ``forecast``: the eval-time forecast heatmap and line-out settings.
- ``video``: the eval-time forecast comparison video. The visualize pipeline renders it
  from the paired forecast file, and ``rollout_plots`` reuses the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from neurde.utils.fs import PathLike, as_path

type CorrelationMethod = Literal["pearson", "spearman"]
type YScale = Literal["linear", "log", "symlog"]
type FigureFormat = Literal["png", "jpg", "svg", "pdf"]
# The formats that hold shapes, not pixels: ``dpi`` does not scale them.
VECTOR_FIGURE_FORMATS: frozenset[FigureFormat] = frozenset({"svg", "pdf"})


class FigureOutputConfig(BaseModel):
    """
    The file that every static figure is written to.

    ``format`` is the file suffix. ``dpi`` is the resolution of the raster formats. A
    figure is laid out in inches and a backend draws 100 pixels per inch, so ``dpi=150``
    writes 1.5 times that. ``svg`` and ``pdf`` are vector formats, so ``dpi`` only sets
    the resolution of the images inside them. ``jpg`` has no transparency and is written
    on white.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The file format of every static figure. Videos ignore it.
    format: FigureFormat = "png"
    # The resolution of the raster formats, in pixels per inch. The value is positive.
    dpi: int = Field(default=150, gt=0)

    def path(self, directory: PathLike, stem: str) -> Path:
        """
        Return the file path of a figure.

        Args:
            directory: The directory of the figure.
            stem: The file name without the suffix.

        Returns:
            ``<directory>/<stem>.<format>``, the one place where a figure's file is
            named.
        """
        return as_path(directory) / f"{stem}.{self.format}"


class PlotCorrelationMatrixConfig(BaseModel):
    """Pixel-level cross-direction correlation maps for closure pretrain diagnostics."""

    model_config = ConfigDict(extra="forbid")

    # False draws no correlation maps. The maps also need at least two
    # ``channel_indices`` in the enclosing ``plots.training`` block.
    enabled: bool = True
    # True draws the correlation grid of the target as well, beside those of the
    # prediction and the error.
    log_target: bool = True
    # The tracker key prefix of the maps. The keys are ``{prefix}/{variable}/{kind}``
    # with ``kind`` ``pred``, ``error`` or ``target``.
    tracker_prefix: str = "equilibrium_corr"
    # The correlation coefficient between two lattice directions, Pearson or Spearman
    # rank.
    method: CorrelationMethod = "pearson"


class PlotTrainingConfig(BaseModel):
    """
    Periodic snapshots of prediction, target and error during component training.

    The learned closure equilibrium pretrain and the stabilizer pretrain use it, through
    ``plots=learned_closure_pretrain`` and ``plots=stabilizer_pretrain``.
    """

    model_config = ConfigDict(extra="forbid")

    # False turns off the snapshots and the correlation maps of this block.
    enabled: bool = True
    # Snapshot cadence in optimizer steps. ``None`` inherits ``runtime_logging.every_n``.
    step_every_n: int | None = None
    # The index of the validation sample that every snapshot forwards. The trainer clips
    # it to the last sample.
    sample_index: int = 0
    # The field keys to plot. None or an empty list takes ``target_dists`` of the
    # dataset, or for a stabilizer ``target_mesoscopic`` or ``stability_scale``.
    variables: list[str] | None = None
    # The lattice directions to draw, by channel index. None draws every channel.
    channel_indices: list[int] | None = None
    # The pair ``(axis, index)``, written ``[axis, index]`` in YAML. It cuts a 2-D sample
    # at ``index`` along the spatial axis ``axis`` and draws lines. A list of any other
    # length is refused. None draws heatmaps.
    line_out: tuple[int, int] | None = None
    # True sends each figure from memory to the experiment tracker (W&B or MLflow) when
    # the run has one.
    log_tracker: bool = True
    # True writes each figure to ``<plot_dir>/training/``.
    save_disk: bool = True
    # Tracker key prefix (W&B or MLflow pane). Keys are ``{prefix}/{variable}``.
    tracker_prefix: str = "equilibrium"
    # The settings of the cross-direction correlation maps. None means the defaults of
    # ``PlotCorrelationMatrixConfig``, enabled.
    correlation_matrix: PlotCorrelationMatrixConfig | None = None


class PlotForecastConfig(BaseModel):
    """The eval-time forecast plot settings."""

    model_config = ConfigDict(extra="forbid")

    # The line-outs to draw, each a mapping with ``axis`` and ``index``. Each writes a
    # ``line_ax<axis>_i<index>`` directory. None draws none.
    line_out: list[dict[str, int]] | None = None
    # The forecast horizons, in steps, that the plots draw. None draws every horizon of
    # each start. A listed value that is no horizon is skipped.
    pred_lengths: list[int] | None = None
    # True writes the heatmap figures to a ``heatmap`` directory.
    heatmap: bool = False


class PlotVideoConfig(BaseModel):
    """
    The video rendering settings.

    Every video that the visualize pipeline renders reads them: the standalone
    ``rollout_plots`` video and the forecast comparison video that the eval writes
    beside its plots.

    ``duration_s`` stretches the video to about that many seconds by repeating frames.
    ``None`` keeps one frame per recorded step.
    """

    model_config = ConfigDict(extra="forbid")

    # False renders no video.
    enabled: bool = True
    # The frames per second of the video file.
    fps: int = 30
    # The target length of the video, in seconds. The encoder repeats each frame to
    # reach it and never drops one. None writes each frame once.
    duration_s: float | None = None
    # The name of one matplotlib colormap for every panel. None colours each panel by
    # what its field means.
    cmap: str | None = None
    # True puts every panel on a scale symmetric about zero, with the diverging map.
    symmetric: bool = False
    # True draws grey levels and not a colormap.
    grayscale: bool = False


class PlotRolloutStaticConfig(BaseModel):
    """
    The options of a snapshot-only rollout plot.

    ``y_scales`` maps a 1-D field name (``density``, ``pressure`` and others) to the
    scale of its y axis. A field that is not listed gets ``symlog`` where it is positive
    and spans 3 to 12 decades. Otherwise it gets ``linear``. ``log`` falls back to
    ``symlog`` for a field that is not positive. A ``symlog`` axis is linear within a
    threshold set from the data and logarithmic outside. The ``rollout_plots=sedov`` and
    ``rollout_plots=leblanc`` presets set it for those cases.

    ``symmetric`` forces every 2-D panel onto the diverging map with zero-centred
    limits. Without it, the map follows what the field means. Signed quantities such as
    velocity are diverging, and the rest are sequential.
    """

    model_config = ConfigDict(extra="forbid")

    # The arrangement of 1-D line panels. ``panels`` makes a 2 x 2 grid for four fields
    # and ``row`` makes one row. A 2-D snapshot ignores it.
    layout: Literal["panels", "row"] = "panels"
    # The cell shape of 2-D heatmaps. ``equal`` gives one x unit and one y unit the same
    # length. ``auto`` fills the panel.
    aspect: Literal["auto", "equal"] = "auto"
    # The interval ``(low, high)`` of x that every 2-D panel shows, in the length unit
    # of the rollout grid. None shows the whole domain.
    xlim: tuple[float, float] | None = None
    # The interval of y that every 2-D panel shows, as ``xlim``.
    ylim: tuple[float, float] | None = None
    # True makes every 2-D panel signed. The class docstring gives the default rule.
    symmetric: bool = False
    # The y-axis scale of a 1-D panel, by field name. The class docstring gives the rule
    # for a field that is not listed.
    y_scales: Mapping[str, YScale] = Field(default_factory=dict)


class PlotRolloutConfig(BaseModel):
    """
    The grouped rollout visualization, as a snapshot or as a video.

    The ``rollout_plots`` presets of ``python -m neurde.apps.visualize`` use it.
    """

    model_config = ConfigDict(extra="forbid")

    # ``snapshot`` writes one image for each entry of ``time_indices``. ``video``
    # encodes the recorded slots. A paired forecast file renders only as ``video``.
    mode: Literal["snapshot", "video"] = "video"
    # The observable names to draw. ``grad:<field>`` draws the gradient magnitude of a
    # scalar observable. None or an empty list draws every plottable one.
    fields: list[str] | None = None
    # The time slots that a snapshot draws. A negative index counts from the end, so
    # ``-1`` is the last. A video ignores it.
    time_indices: list[int] = Field(default_factory=lambda: [-1])
    # The step between the recorded slots that a video encodes. A value below 1 counts
    # as 1. A snapshot ignores it.
    stride: int = 1
    # The number of panel rows in a 2-D video frame. None lets the renderer choose the
    # layout. A 1-D video ignores it.
    tile_rows: int | None = None
    # The number of frames between two progress reports of the video encode. None gives
    # about 20 reports for each phase.
    progress_every_n: int | None = None
    # True draws the analytic reference of ``simulations/<group>/reference.py`` when it
    # can sample the rollout. A 2-D video ignores it.
    show_reference: bool = True
    # The layout and scale options of a snapshot. A video ignores them.
    static: PlotRolloutStaticConfig = PlotRolloutStaticConfig()
    # The video settings. None writes no video in ``video`` mode.
    video: PlotVideoConfig | None = None


class PlotSimulateCellMapsConfig(BaseModel):
    """
    Live heatmaps of the per-cell maps during simulate rollouts.

    The block has no cadence field. The run plots every ``runtime_logging.every_n``
    steps, and ``every_n: 0`` plots nothing.
    """

    model_config = ConfigDict(extra="forbid")

    # True plots the window means of the per-cell maps. The run forces it off
    # when ``runtime_logging.store_cell_maps`` is false.
    enabled: bool = False
    # True sends the plots to the experiment tracker. The run plots only when
    # ``enabled`` and ``log_tracker`` are both true.
    log_tracker: bool = True
    # The tracker key prefix of the plots. An empty value takes ``sim_stats/cell_maps``.
    tracker_prefix: str = "sim_stats/cell_maps"


class PlotSimulateConfig(BaseModel):
    """The live visualization of simulate and eval runs (tracker heatmaps)."""

    model_config = ConfigDict(extra="forbid")

    # The tracker heatmaps of the per-cell maps, such as the Newton and NR iteration counts.
    cell_maps: PlotSimulateCellMapsConfig = Field(
        default_factory=PlotSimulateCellMapsConfig
    )


class PlotsConfig(BaseModel):
    """
    The top-level plotting configuration of the pipeline apps: train, eval and simulate.

    The ``plots`` Hydra group loads it (``configs/plots/<name>.yaml``). The standalone
    visualization of a rollout file uses :class:`RolloutPlotsConfig` instead.
    """

    model_config = ConfigDict(extra="forbid")

    # The library that draws the static figures of the run.
    # ``plotly`` writes static images through Kaleido.
    backend: Literal["matplotlib", "plotly"] = "matplotlib"
    # The file format and resolution of the static figures.
    output: FigureOutputConfig = FigureOutputConfig()
    # The snapshots during component training. None draws none, and only a training task
    # reads it.
    training: PlotTrainingConfig | None = None
    # True replaces the difference row of a 2-D prediction and target figure by
    # ``log10|error|``. The pointwise eval and the forecast eval both draw such figures.
    error_log_scale: bool = False
    # The eval-time forecast plots. None draws none, and the forecast file is still
    # written. An empty block draws the defaults of ``PlotForecastConfig``.
    forecast: PlotForecastConfig | None = None
    # The forecast comparison video of an eval. None writes no video.
    video: PlotVideoConfig | None = None
    # The live tracker plots of a simulate or eval run. None draws none.
    simulate: PlotSimulateConfig | None = None


class RolloutPlotsConfig(BaseModel):
    """
    The plotting config for the standalone visualization of a rollout file.

    The Hydra group ``rollout_plots/`` loads it
    (``configs/rollout_plots/<preset>.yaml``).
    """

    model_config = ConfigDict(extra="forbid")

    # The library that draws the snapshots.
    # ``plotly`` writes static images through Kaleido.
    backend: Literal["matplotlib", "plotly"] = "matplotlib"
    # The file format and resolution of the snapshots.
    output: FigureOutputConfig = FigureOutputConfig()
    # The mode, the fields, the time indices and the video of the rollout visualization.
    rollout: PlotRolloutConfig = PlotRolloutConfig()
