# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout videos of grouped HDF5 and ADIOS2 files.

A 1-D rollout gives a line-plot animation, with the analytic reference behind the line when the
case has one. A 2-D rollout gives a heatmap video with one panel per field. ``render_video``
picks one by dimension. ``stream_line_video`` also draws the 1-D forecast video.

The file is separate from ``neurde.viz.rollout.snapshot`` because a video streams frames to an
encoder, and a snapshot hands one figure to a backend. ``neurde.viz.rollout.run_from_config``
imports ``render_video``, and ``neurde.viz.rollout.forecast`` imports ``stream_line_video``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.lines import Line2D

from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.figures.layout import PX_PER_INCH
from neurde.viz.figures.scale import (
    Y_PAD_FRACTION,
    auto_y_scale,
    is_positive,
    is_signed,
    symlog_threshold,
)
from neurde.viz.figures.spec import REFERENCE, SOLVER, SYMLOG_LINSCALE, SeriesStyle
from neurde.viz.rollout.context import (
    RolloutVizContext,
    display_coordinates,
    display_geometry,
    read_plot_time_axis,
    read_viz_field_series,
    read_viz_slab,
)
from neurde.viz.rollout.fields import (
    FieldPanel,
    apply_derivative,
    field_axis_label,
    field_panel_title,
    to_numpy,
    video_panel_label,
)
from neurde.viz.rollout.snapshot import load_analytic_reference
from neurde.viz.video import (
    LABEL_BACKGROUND,
    LABEL_GREY,
    LABEL_PAD_PX,
    IncrementalVideoWriter,
    VideoEncodeProgress,
    figure_rgba,
    fitted_label,
    resolve_linear_panel_tile_rows,
    stream_panel_video,
)

# Height (px) of the footer strip that lists the overlay styles under a 2-D video.
LEGEND_BAR_PX = 26

# Where a line-panel figure stacks, as fractions of its height from the bottom: the frame
# title hangs from TITLE_TOP, the legend from LEGEND_TOP below it, and the panels (their
# own titles included) end at PANELS_TOP.
TITLE_TOP = 0.99
LEGEND_TOP = 0.925
PANELS_TOP = 0.84

# The share of the x range a line panel leaves clear on each side of the line.
X_MARGIN_FRACTION = 0.02


def video_time_indices(reader: GroupedRolloutReader, stride: int) -> list[int]:
    """
    Return every ``stride``-th recorded slot of the rollout.

    A thinned rollout has blank slots, which the result leaves out.

    Args:
        reader: The open reader of the rollout.
        stride: The step between the slots. A value below 1 counts as 1.

    Returns:
        The recorded time slots, ascending.
    """
    return reader.recorded_slots()[:: max(1, stride)].tolist()


class _LinePanelFigure:
    """One figure of 1-D line panels, redrawn in place for every frame."""

    def __init__(
        self,
        x: np.ndarray,
        panels: tuple[FieldPanel, ...],
        *,
        title: str,
        time_label: str,
        with_reference: bool,
        series: SeriesStyle,
        reference: SeriesStyle,
    ) -> None:
        import matplotlib.pyplot as plt

        self._x = x
        self._title = f"{title}  {time_label}"
        self._panels = panels
        self.fig, axes = plt.subplots(
            1, len(panels), figsize=(4.1 * len(panels), 3.6), squeeze=False
        )
        self._axes = axes[0]
        lo, hi = float(x.min()), float(x.max())
        pad = X_MARGIN_FRACTION * (hi - lo if hi > lo else 1.0)
        self._series: list[Line2D] = []
        self._reference: list[Line2D] = []
        for ax, panel in zip(self._axes, panels, strict=True):
            if with_reference:
                (ref_line,) = ax.plot(
                    [],
                    [],
                    color=reference.color,
                    lw=1.4,
                    alpha=reference.alpha,
                    label=reference.label,
                )
                self._reference.append(ref_line)
            (line,) = ax.plot(
                x,
                np.full_like(x, np.nan),
                color=series.color,
                lw=1.25,
                alpha=series.alpha,
                label=series.label,
            )
            self._series.append(line)
            ax.set_title(field_panel_title(panel), fontsize=11)
            ax.set_xlabel("x")
            ax.set_ylabel(field_axis_label(panel))
            ax.grid(True, alpha=0.22)
            # Set here, not by autoscale: the line starts as NaN, which autoscale
            # ignores, and a frame only sets its y data, so the x limits would stay at
            # matplotlib's default of about +-0.05 and the line would be off the axes.
            ax.set_xlim(lo - pad, hi + pad)
        handles = [*self._reference[:1], self._series[0]]
        self.fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, LEGEND_TOP),
            ncol=len(handles),
            frameon=False,
            fontsize=9,
        )
        self.fig.tight_layout(rect=(0.02, 0.04, 0.98, PANELS_TOP))

    def close(self) -> None:
        """Close the figure."""
        import matplotlib.pyplot as plt

        plt.close(self.fig)

    def draw(
        self,
        series: dict[FieldPanel, np.ndarray],
        reference: dict[FieldPanel, np.ndarray] | None,
        *,
        time_value: float,
    ) -> np.ndarray:
        """
        Draw one frame and return its pixels.

        Args:
            series: The line of each panel at this time.
            reference: The line behind each panel, or ``None`` for none at this time.
            time_value: The time that the frame title shows.

        Returns:
            The RGB pixels of the figure, shape ``(H, W, 3)``.
        """
        for i, (ax, panel) in enumerate(zip(self._axes, self._panels, strict=True)):
            y = series[panel]
            ref = None if reference is None else reference.get(panel)
            self._series[i].set_ydata(y)
            if self._reference:
                self._reference[i].set_visible(ref is not None)
                if ref is not None:
                    self._reference[i].set_data(self._x, ref)
            merged = y if ref is None else np.concatenate([y, ref])
            merged = merged[np.isfinite(merged)]
            ax.set_yscale("linear")
            if (
                merged.size
                and is_positive(panel.field, panel.derivative)
                and auto_y_scale(merged) == "symlog"
            ):
                ax.set_yscale(
                    "symlog",
                    linthresh=symlog_threshold(merged),
                    linscale=SYMLOG_LINSCALE,
                )
            finite_y = y[np.isfinite(y)]
            if finite_y.size:
                lo, hi = float(finite_y.min()), float(finite_y.max())
                pad = Y_PAD_FRACTION * (hi - lo if hi > lo else max(abs(lo), 1.0))
                ax.set_ylim(lo - pad, hi + pad)
        self.fig.suptitle(
            f"{self._title} = {time_value:.6g}", fontsize=12, y=TITLE_TOP, va="top"
        )
        return figure_rgba(self.fig)[:, :, :3]


def _make_overlay_legend_bar(
    frame_width: int,
    entries: list[tuple[str, str]],
    *,
    bar_height: int = LEGEND_BAR_PX,
) -> np.ndarray:
    """Return a dark footer strip with a colour swatch and a label per overlay style."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    if not entries:
        return np.full((1, frame_width, 3), LABEL_GREY, dtype=np.uint8)

    n = len(entries)
    fig = plt.figure(
        figsize=(frame_width / PX_PER_INCH, bar_height / PX_PER_INCH), dpi=PX_PER_INCH
    )
    fig.patch.set_facecolor(LABEL_BACKGROUND)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_facecolor(LABEL_BACKGROUND)
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    for i, (label, color) in enumerate(entries):
        x0 = i + 0.08
        ax.add_patch(
            plt.Rectangle(
                (x0, 0.22),
                0.18,
                0.56,
                facecolor=to_rgb(color),
                edgecolor="white",
                linewidth=0.6,
                transform=ax.transData,
                clip_on=False,
            )
        )
        text, size = fitted_label(
            fig, label, frame_width / n * (1.0 - 0.32) - LABEL_PAD_PX
        )
        ax.text(
            i + 0.32,
            0.5,
            text,
            ha="left",
            va="center",
            color="white",
            fontsize=size,
            fontweight="bold",
            transform=ax.transData,
        )
    img = figure_rgba(fig)[:, :, :3]
    plt.close(fig)
    result = np.full((bar_height, frame_width, 3), LABEL_GREY, dtype=np.uint8)
    h_c = min(img.shape[0], bar_height)
    w_c = min(img.shape[1], frame_width)
    result[:h_c, :w_c] = img[:h_c, :w_c]
    return result


def _overlay_compose_and_legend(
    ctx: RolloutVizContext,
) -> tuple[
    Callable[[int, np.ndarray], np.ndarray] | None, Callable[[int], np.ndarray] | None
]:
    """
    Build the RGB tint compositor and the footer legend for the recording overlays.

    The compositor tints the layers that the frame was recorded with, so an overlay of an
    obstacle that moves follows it. The legend names the layers that have cells in the
    first frame or the last.

    Args:
        ctx: The context of the rollout.

    Returns:
        The compositor of the time slot and the panel RGB, and the footer builder. Both are
        ``None`` when there are no non-empty overlay layers.
    """
    from matplotlib.colors import to_rgb

    from neurde.viz.figures.build.heatmap import prepare_boundary_overlays

    first = display_geometry(ctx, 0).overlays
    if not first:
        return None, None
    shape = tuple(first[0].mask.shape[-2:])

    @functools.lru_cache(maxsize=2)
    def tints_at(
        time_index: int,
    ) -> list[tuple[np.ndarray, np.ndarray, float, str, str, str]]:
        return [
            (
                layer.mask,
                np.asarray(to_rgb(layer.color), dtype=np.float64) * 255.0,
                layer.alpha,
                layer.key,
                layer.label,
                layer.color,
            )
            for layer in prepare_boundary_overlays(
                display_geometry(ctx, time_index).overlays, shape=shape
            )
        ]

    seen: dict[str, tuple[str, str]] = {}
    for time_index in (0, -1):
        for *_m, key, label, color in tints_at(time_index):
            seen.setdefault(key, (label, color))
    if not seen:
        return None, None

    def compose_panel_rgb(time_index: int, rgb: np.ndarray) -> np.ndarray:
        out = np.asarray(rgb, dtype=np.float64).copy()
        for mask, color, alpha, *_rest in tints_at(time_index):
            if mask.shape != out.shape[:2]:
                raise ValueError(f"overlay mask {mask.shape} != panel {out.shape[:2]}")
            out[mask] = (1.0 - alpha) * out[mask] + alpha * color
        return np.clip(out, 0, 255).astype(np.uint8)

    legend_entries = list(seen.values())

    def footer_rgb(frame_width: int) -> np.ndarray:
        return _make_overlay_legend_bar(frame_width, legend_entries)

    return compose_panel_rgb, footer_rgb


def stream_line_video(
    out_path: Path | str,
    *,
    x: np.ndarray,
    panels: tuple[FieldPanel, ...],
    title: str,
    time_label: str,
    time_indices: Sequence[int],
    time_value: Callable[[int], float],
    load_series: Callable[[int], dict[FieldPanel, np.ndarray]],
    load_reference: Callable[[int], dict[FieldPanel, np.ndarray] | None] | None = None,
    series: SeriesStyle = SOLVER,
    reference: SeriesStyle = REFERENCE,
    fps: int = 30,
    frame_repeat: int = 1,
    progress: VideoEncodeProgress | None = None,
) -> tuple[int, int, int]:
    """
    Encode a line-plot animation, one frame per entry of *time_indices*.

    The video writes each frame *frame_repeat* times. ``load_series(t)`` gives the line of each
    panel at ``t``. ``load_reference(t)`` gives the line drawn behind it, or ``None`` for none at
    that ``t``. A video with no ``load_reference`` has no reference line and no legend entry. The
    *series* and *reference* styles draw the two lines and name them in the legend. The title and
    the time label head each frame as ``<title>  <time_label> = <time_value(t)>``.

    Args:
        out_path: The video file to write.
        x: The cell centres along the line.
        panels: The panels to draw, one axes each.
        title: The first part of the frame title.
        time_label: The label of the time in the frame title.
        time_indices: The time indices of the frames.
        time_value: The function that maps a time index to the time shown in the title.
        load_series: The function that loads the line of each panel at a time index.
        load_reference: The function that loads the reference line of each panel at a time
            index. ``None`` draws no reference.
        series: The style of the line of the series.
        reference: The style of the reference line.
        fps: The frames per second.
        frame_repeat: The number of times the video writes each frame.
        progress: The progress reporter of the encode. ``None`` reports nothing.

    Returns:
        The shape ``(n_frames, height, width)`` of the encoded video.

    Raises:
        ValueError: If *frame_repeat* is below 1.
    """
    if frame_repeat < 1:
        raise ValueError(f"frame_repeat must be at least 1, got {frame_repeat}")
    progress = progress or VideoEncodeProgress(None, every_n=1)
    shape = (len(time_indices), 0, 0)
    progress.start_phase("encode", len(time_indices))
    with (
        closing(
            _LinePanelFigure(
                x,
                panels,
                title=title,
                time_label=time_label,
                with_reference=load_reference is not None,
                series=series,
                reference=reference,
            )
        ) as figure,
        IncrementalVideoWriter(out_path, fps=fps) as writer,
    ):
        for step, t_idx in enumerate(time_indices, start=1):
            frame = figure.draw(
                load_series(t_idx),
                None if load_reference is None else load_reference(t_idx),
                time_value=time_value(t_idx),
            )
            shape = (len(time_indices), *frame.shape[:2])
            for _ in range(frame_repeat):
                writer.append(frame)
            progress.tick(step)
    return shape


def render_1d_video(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    out_path: Path | str,
    *,
    fields: tuple[FieldPanel, ...],
    fps: int = 30,
    sim: int = 0,
    stride: int = 1,
    frame_repeat: int = 1,
    show_reference: bool = True,
    progress: VideoEncodeProgress | None = None,
) -> dict[str, Any]:
    """
    Encode a line-plot animation of a 1-D rollout, one frame per recorded time index.

    The video draws the analytic reference of the case behind the series, when the case has one. A
    panel with a ``derivative`` shows it of the recorded series and of the reference.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        out_path: The video file to write.
        fields: The panels to draw.
        fps: The frames per second.
        sim: The simulation index in the file.
        stride: The step between the recorded slots.
        frame_repeat: The number of times the video writes each frame.
        show_reference: Whether to draw the analytic reference when the case has one.
        progress: The progress reporter of the encode. ``None`` reports nothing.

    Returns:
        The summary of the encode with the keys ``shape``, ``n_times``, ``fields`` and
        ``show_reference``. ``shape`` is ``(n_frames, height, width)``. ``show_reference`` is
        true when the video drew a reference.

    Raises:
        ValueError: If the rollout is not 1-D.
    """
    if ctx.dimension != 1:
        raise ValueError("render_1d_video requires a 1D rollout")

    coordinates = display_coordinates(ctx)
    (x,) = coordinates
    series = {
        panel: read_viz_field_series(
            reader, panel.field, ctx, sim=sim, channel=panel.channel
        )
        for panel in fields
    }
    times, time_label = read_plot_time_axis(reader)
    time_indices = video_time_indices(reader, stride)

    def reference_at(t_idx: int) -> dict[FieldPanel, np.ndarray] | None:
        ref = load_analytic_reference(reader, ctx, time_index=t_idx)
        if ref is None:
            return None
        return {
            panel: apply_derivative(to_numpy(ref[panel.field]), panel, coordinates)
            for panel in fields
            if panel.field in ref
        }

    # Whether the case has a reference does not change along the rollout.
    has_reference = show_reference and reference_at(time_indices[0]) is not None
    shape = stream_line_video(
        out_path,
        x=x,
        panels=fields,
        title=ctx.group,
        time_label=time_label,
        time_indices=time_indices,
        time_value=lambda t_idx: float(times[t_idx]),
        load_series=lambda t_idx: {
            panel: apply_derivative(values[t_idx], panel, coordinates)
            for panel, values in series.items()
        },
        load_reference=reference_at if has_reference else None,
        fps=fps,
        frame_repeat=frame_repeat,
        progress=progress,
    )
    return {
        "shape": shape,
        "n_times": ctx.n_times,
        "fields": fields,
        "show_reference": has_reference,
    }


def render_2d_panel_video(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    out_path: Path | str,
    *,
    fields: tuple[FieldPanel, ...],
    fps: int = 30,
    sim: int = 0,
    stride: int = 1,
    frame_repeat: int = 1,
    tile_rows: int | None = None,
    cmap: str | None = None,
    grayscale: bool = False,
    symmetric: bool = False,
    progress: VideoEncodeProgress | None = None,
) -> dict[str, Any]:
    """
    Encode a heatmap video of a 2-D rollout, with one panel per field.

    Row 0 of a slab, the lowest ``y``, is at the bottom of its panel. The video draws the overlays
    of the recording geometry over each panel and lists their styles in a footer.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        out_path: The video file to write.
        fields: The panels to draw. There must be at least one.
        fps: The frames per second.
        sim: The simulation index in the file.
        stride: The step between the recorded slots.
        frame_repeat: The number of times the video writes each frame.
        tile_rows: The number of rows of panels. ``None`` stacks the panels along the shorter
            spatial dimension.
        cmap: The name of one colour map for every panel. ``None`` colours by what the panel shows.
        grayscale: Whether to draw in grayscale.
        symmetric: Whether to put every panel on a scale symmetric about zero.
        progress: The progress reporter of the encode. ``None`` reports nothing.

    Returns:
        The summary of the encode with the keys ``shape``, ``n_times``, ``fields``,
        ``panel_bounds`` and ``tile_rows``. ``shape`` is ``(n_frames, n_panels, height, width)``.

    Raises:
        ValueError: If the rollout is not 2-D or *fields* is empty.
    """
    if ctx.dimension != 2:
        raise ValueError("render_2d_panel_video requires a 2D rollout")
    if not fields:
        raise ValueError("fields must be non-empty")

    time_indices = video_time_indices(reader, stride)
    panel_labels = [video_panel_label(panel) for panel in fields]
    panel_symmetric = [
        True if symmetric else is_signed(p.field, p.derivative) for p in fields
    ]
    compose_rgb, footer_rgb = _overlay_compose_and_legend(ctx)

    coordinates = display_coordinates(ctx)

    def load_slabs(t_idx: int) -> np.ndarray:
        slabs = [
            apply_derivative(
                read_viz_slab(
                    reader, panel.field, t_idx, ctx, sim=sim, channel=panel.channel
                ),
                panel,
                coordinates,
            )
            for panel in fields
        ]
        return np.stack(slabs, axis=0)

    first = load_slabs(time_indices[0])
    _, height, width = first.shape
    layout_tile_rows = resolve_linear_panel_tile_rows(
        height,
        width,
        len(fields),
        tile_rows=tile_rows,
    )
    stream_meta = stream_panel_video(
        out_path,
        time_indices=time_indices,
        load_slabs=load_slabs,
        panel_labels=panel_labels,
        tile_rows=layout_tile_rows,
        panel_symmetric=panel_symmetric,
        frame_repeat=frame_repeat,
        fps=fps,
        cmap=cmap,
        grayscale=grayscale,
        symmetric=symmetric,
        compose_panel_rgb=compose_rgb,
        footer_rgb=footer_rgb,
        progress=progress,
    )
    return {
        "shape": (
            stream_meta["n_frames"],
            stream_meta["n_panels"],
            *stream_meta["spatial_shape"],
        ),
        "n_times": ctx.n_times,
        "fields": fields,
        "panel_bounds": stream_meta["panel_bounds"],
        "tile_rows": stream_meta["tile_rows"],
    }


def render_video(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    out_path: Path | str,
    *,
    fields: tuple[FieldPanel, ...],
    fps: int = 30,
    stride: int = 1,
    frame_repeat: int = 1,
    tile_rows: int | None = None,
    cmap: str | None = None,
    grayscale: bool = False,
    symmetric: bool = False,
    show_reference: bool = True,
    progress: VideoEncodeProgress | None = None,
) -> dict[str, Any]:
    """
    Encode the video of a rollout, as a line plot or a heatmap by dimension.

    The 1-D video ignores *tile_rows*, *cmap*, *grayscale* and *symmetric*. The 2-D video ignores
    *show_reference*.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        out_path: The video file to write.
        fields: The panels to draw.
        fps: The frames per second.
        stride: The step between the recorded slots.
        frame_repeat: The number of times the video writes each frame.
        tile_rows: The number of rows of panels in a 2-D video. ``None`` stacks the panels along
            the shorter spatial dimension.
        cmap: The name of one colour map for every panel of a 2-D video.
        grayscale: Whether a 2-D video draws in grayscale.
        symmetric: Whether a 2-D video puts every panel on a scale symmetric about zero.
        show_reference: Whether a 1-D video draws the analytic reference.
        progress: The progress reporter of the encode. ``None`` reports nothing.

    Returns:
        The summary from :func:`render_1d_video` or :func:`render_2d_panel_video`.
    """
    if ctx.dimension == 1:
        return render_1d_video(
            reader,
            ctx,
            out_path,
            fields=fields,
            fps=fps,
            stride=stride,
            frame_repeat=frame_repeat,
            show_reference=show_reference,
            progress=progress,
        )
    return render_2d_panel_video(
        reader,
        ctx,
        out_path,
        fields=fields,
        fps=fps,
        stride=stride,
        frame_repeat=frame_repeat,
        tile_rows=tile_rows,
        cmap=cmap,
        grayscale=grayscale,
        symmetric=symmetric,
        progress=progress,
    )
