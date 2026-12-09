# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Video primitives: colour calibration of streamed slabs and multi-panel encoding.

The main names are:

- ``PanelStreamingCalibrator``: histogram calibration over streamed slabs.
- ``IncrementalVideoWriter``: appends RGB frames to an mp4 or a gif.
- ``stream_panel_video``: encodes several panels with memory that does not grow with the
  number of time steps.

``neurde.viz.rollout`` (``video``, ``forecast`` and ``run_from_config``) imports these
primitives. They take slabs from a callback and read no rollout file, so scripts and
package code share one encoder.
"""

from __future__ import annotations

import functools
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, TypedDict, Unpack

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from neurde.logging.stdio import LogKwargs
from neurde.utils.cadence import should_log_every_n_step
from neurde.viz.figures.layout import PX_PER_INCH
from neurde.viz.figures.scale import (
    DIVERGING_CMAP,
    HIGH_PERCENTILE,
    LOW_PERCENTILE,
    SEQUENTIAL_CMAP,
    straddles_zero,
    widen_empty_range,
)

# Label bars: height and background (RGB grey) of a strip, the room left at each end of a
# label, and the font sizes (pt) a label is fitted between.
LABEL_BAR_PX = 22
LABEL_GREY = 26
LABEL_BACKGROUND = (LABEL_GREY / 255.0, LABEL_GREY / 255.0, LABEL_GREY / 255.0)
LABEL_PAD_PX = 4
LABEL_MAX_PT = 9.0
LABEL_MIN_PT = 6.0

# A panel narrower than this many pixels is upscaled, by an integer factor, until it is
# at least this wide; the frame is never made wider than ``MAX_FRAME_PX`` by it.
MIN_PANEL_PX = 160
MAX_FRAME_PX = 1920

# Histogram bins per scale group of the streamed colour calibration (at least
# ``MIN_CALIBRATION_BINS``), and the magnitude a colour range wider than float64 can
# span is capped to.
CALIBRATION_BINS = 8192
MIN_CALIBRATION_BINS = 16
CALIBRATION_RANGE_CAP = 1e100

# Constant rate factor of the mp4 encoder (lower is larger and sharper).
MP4_CRF = 23

# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------


class _ProgressLog(Protocol):
    def info(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None: ...


def resolve_progress_every_n(total: int, configured: int | None) -> int:
    """
    Return the number of steps between two progress reports.

    Args:
        total: Number of steps in the phase.
        configured: Steps between two reports. ``None`` gives about 20 reports for each
            phase.

    Returns:
        The number of steps, at least 1.
    """
    if configured is not None:
        return max(1, configured)
    return max(1, total // 20)


class VideoEncodeProgress:
    """
    Throttled phase and step logging for long streaming encodes.

    Args:
        log: Logger with an ``info`` method. ``None`` turns every report into a no-op.
        every_n: Steps between two progress reports, at least 1.
        prefix: Text that starts every message.
    """

    __slots__ = ("_every_n", "_log", "_phase", "_phase_t0", "_prefix", "_total")

    def __init__(
        self,
        log: _ProgressLog | None,
        *,
        every_n: int,
        prefix: str = "[rollout viz]",
    ) -> None:
        self._log = log
        self._every_n = max(1, every_n)
        self._prefix = prefix
        self._phase = ""
        self._total = 0
        self._phase_t0 = 0.0

    @classmethod
    def create(
        cls,
        log: _ProgressLog | None,
        *,
        n_frames: int,
        every_n: int | None = None,
        prefix: str = "[rollout viz]",
    ) -> VideoEncodeProgress:
        """
        Create a progress reporter for an encode of ``n_frames`` frames.

        With no ``log`` every report is a no-op.

        Args:
            log: Logger with an ``info`` method, or ``None``.
            n_frames: Number of frames of the encode.
            every_n: Steps between two progress reports. ``None`` gives about 20 reports
                for each phase (:func:`resolve_progress_every_n`).
            prefix: Text that starts every message.

        Returns:
            The progress reporter.
        """
        return cls(
            log,
            every_n=resolve_progress_every_n(n_frames, every_n),
            prefix=prefix,
        )

    def info(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message to the logger, if there is one.

        Args:
            msg: Message with ``%`` placeholders.
            *args: Values for the placeholders.
            **kwargs: Keyword arguments for the logger.
        """
        if self._log is not None:
            self._log.info(msg, *args, **kwargs)

    def start_phase(self, phase: str, total: int) -> None:
        """
        Start a phase and log its start.

        Args:
            phase: Name of the phase.
            total: Number of steps in the phase, at least 1.
        """
        self._phase = phase
        self._total = max(1, total)
        self._phase_t0 = time.monotonic()
        self.info("%s %s: starting (%d steps)", self._prefix, phase, self._total)

    def tick(self, step: int) -> None:
        """
        Report progress for a step of the current phase.

        The report appears every ``every_n`` steps and at the last step. It gives the
        rate and the estimated remaining time.

        Args:
            step: Step index within the phase, counted from 1.
        """
        if self._log is None:
            return
        if not should_log_every_n_step(
            step, self._every_n, force_final=(step == self._total)
        ):
            return
        elapsed = time.monotonic() - self._phase_t0
        rate = step / elapsed if elapsed > 0 else 0.0
        remaining = self._total - step
        eta = remaining / rate if rate > 0 else 0.0
        self._log.info(
            "%s %s: %d/%d (%.2f steps/s, ETA %.0fs)",
            self._prefix,
            self._phase,
            step,
            self._total,
            rate,
            eta,
        )


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def _histogram_bin_edges(lo: float, hi: float, n_bins: int) -> np.ndarray:
    """Build strictly increasing histogram edges, even for extreme float ranges."""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)

    span = hi - lo
    max_abs = max(abs(lo), abs(hi))
    max_span = np.finfo(np.float64).max / max(n_bins + 2, 2)
    if not np.isfinite(span) or span > max_span or max_abs > max_span:
        warnings.warn(
            f"Extreme value range [{lo}, {hi}] for colorscale calibration; "
            "capping bin edges for visualization.",
            RuntimeWarning,
        )
        cap = min(max_abs, CALIBRATION_RANGE_CAP)
        if lo >= 0.0:
            lo, hi = 0.0, max(cap, 1.0)
        elif hi <= 0.0:
            lo, hi = -max(cap, 1.0), 0.0
        else:
            lo, hi = -cap, cap
        span = hi - lo

    step = span / n_bins
    edges = lo + np.arange(n_bins + 1, dtype=np.float64) * step
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        warnings.warn(
            "Failed to build monotonic histogram edges; using [0, 1].",
            RuntimeWarning,
        )
        return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    return edges


def _histogram_percentile(
    counts: np.ndarray,
    edges: np.ndarray,
    percentile: float,
) -> float:
    total = int(counts.sum())
    if total <= 0:
        return 0.0
    target = total * percentile / 100.0
    cdf = np.cumsum(counts)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), len(counts) - 1)
    bin_low = float(edges[idx])
    bin_high = float(edges[idx + 1])
    prev = float(cdf[idx - 1]) if idx > 0 else 0.0
    in_bin = float(counts[idx])
    if in_bin <= 0:
        return bin_low
    frac = (target - prev) / in_bin
    return bin_low + frac * (bin_high - bin_low)


class PanelStreamingCalibrator:
    """
    Bounded-memory colour-scale calibration over streamed slabs.

    Panels of one scale group share one ``(low, high)``. It is pooled over every panel
    of the group across all time steps, so equal values read as equal colours. By
    default each panel is its own group. A group is symmetric when any of its panels is.
    A symmetric group has the range ``[-v, v]``, with ``v`` the percentile of
    ``|data|``.

    ``panel_symmetric[i]`` is ``True`` for a signed panel, ``False`` for a positive one
    and ``None`` for one of unknown meaning. An unknown panel makes its group symmetric
    when the extremes of the group over the whole video run decisively to both sides of
    zero (:func:`~neurde.viz.figures.scale.straddles_zero`). The decision is made once,
    never for each frame, so colours do not flip in time.

    ``symmetric[i]`` says whether panel ``i`` ended up on a symmetric scale. That is the
    scale of its group, not always its own. The value for an unknown panel is final
    after ``begin_histogram_pass``. Two passes feed the calibrator. ``observe_minmax``
    takes every slab. Then ``begin_histogram_pass`` and ``observe_histogram`` take every
    slab again.

    Args:
        n_panels: Number of panels, at least 1.
        scale_groups: Scale group of each panel. ``None`` gives each panel its own
            group.
        panel_symmetric: Meaning of each panel as described above. ``None`` makes every
            panel positive.
        n_bins: Histogram bins for each scale group. The calibrator uses at least
            ``MIN_CALIBRATION_BINS``.

    Raises:
        ValueError: If ``n_panels`` is not positive, or ``scale_groups`` or
            ``panel_symmetric`` does not have one entry for each panel.

    Attributes:
        n_panels: Number of panels.
        n_bins: Histogram bins for each scale group.
        symmetric: Whether each panel is on a symmetric scale.
    """

    def __init__(
        self,
        n_panels: int,
        *,
        scale_groups: Sequence[int] | None = None,
        panel_symmetric: Sequence[bool | None] | None = None,
        n_bins: int = CALIBRATION_BINS,
    ) -> None:
        if n_panels <= 0:
            raise ValueError(f"n_panels must be positive, got {n_panels}")
        groups = list(range(n_panels)) if scale_groups is None else list(scale_groups)
        symmetric = (
            [False] * n_panels if panel_symmetric is None else list(panel_symmetric)
        )
        if len(groups) != n_panels or len(symmetric) != n_panels:
            raise ValueError(
                f"scale_groups ({len(groups)}) and panel_symmetric ({len(symmetric)}) "
                f"need one entry per panel ({n_panels})"
            )
        distinct = sorted(set(groups))
        self.n_panels = n_panels
        self.n_bins = max(MIN_CALIBRATION_BINS, n_bins)
        self._slot = [distinct.index(group) for group in groups]
        self._slot_symmetric = [False] * len(distinct)
        self._slot_unknown = [False] * len(distinct)
        for slot, sym in zip(self._slot, symmetric, strict=True):
            if sym is None:
                self._slot_unknown[slot] = True
            else:
                self._slot_symmetric[slot] |= sym
        self.symmetric = [self._slot_symmetric[slot] for slot in self._slot]
        self._mins = np.full(len(distinct), np.inf, dtype=np.float64)
        self._maxs = np.full(len(distinct), -np.inf, dtype=np.float64)
        self._counts: list[np.ndarray] | None = None
        self._edges: list[np.ndarray] | None = None

    def observe_minmax(self, panel_idx: int, slab: np.ndarray) -> None:
        """
        Take one slab into the first pass, which finds the group extremes.

        Only finite values count.

        Args:
            panel_idx: Index of the panel that the slab belongs to.
            slab: The ``(H, W)`` slab of one time step.
        """
        finite = np.asarray(slab, dtype=np.float64)[np.isfinite(slab)]
        if finite.size == 0:
            return
        slot = self._slot[panel_idx]
        self._mins[slot] = min(self._mins[slot], float(finite.min()))
        self._maxs[slot] = max(self._maxs[slot], float(finite.max()))

    def begin_histogram_pass(self) -> None:
        """
        Fix the symmetry of the unknown panels and start the histograms.

        Call it after ``observe_minmax`` has seen every slab.
        """
        for slot, unknown in enumerate(self._slot_unknown):
            if unknown and not self._slot_symmetric[slot]:
                self._slot_symmetric[slot] = straddles_zero(
                    float(self._mins[slot]), float(self._maxs[slot])
                )
        self.symmetric = [self._slot_symmetric[slot] for slot in self._slot]
        self._counts = [np.zeros(self.n_bins, dtype=np.int64) for _ in self._mins]
        self._edges = []
        for slot, (low, high) in enumerate(zip(self._mins, self._maxs, strict=True)):
            if self._slot_symmetric[slot]:
                low, high = 0.0, max(abs(low), abs(high))
            self._edges.append(_histogram_bin_edges(low, high, self.n_bins))

    def observe_histogram(self, panel_idx: int, slab: np.ndarray) -> None:
        """
        Take one slab into the second pass, which fills the group histogram.

        A symmetric panel adds the magnitudes of the finite values. Values outside the
        bin edges are clipped to them.

        Args:
            panel_idx: Index of the panel that the slab belongs to.
            slab: The ``(H, W)`` slab of one time step.

        Raises:
            RuntimeError: If ``begin_histogram_pass`` has not run.
        """
        if self._counts is None or self._edges is None:
            raise RuntimeError(
                "begin_histogram_pass() must run before observe_histogram()"
            )
        values = np.asarray(slab, dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        if self.symmetric[panel_idx]:
            finite = np.abs(finite)
        slot = self._slot[panel_idx]
        edges = self._edges[slot]
        finite = np.clip(finite, float(edges[0]), float(edges[-1]))
        hist, _ = np.histogram(finite, bins=edges)
        self._counts[slot] += hist.astype(np.int64, copy=False)

    def panel_bounds(self, panel_idx: int) -> tuple[float, float]:
        """
        Return the colour limits of the scale group of a panel.

        The method needs the histogram pass. If no finite value was seen, it warns and
        returns ``(0, 1)``. A range that spans nothing widens by
        :func:`~neurde.viz.figures.scale.widen_empty_range`.

        Args:
            panel_idx: Index of the panel.

        Returns:
            The lower and the upper limit.

        Raises:
            RuntimeError: If the histogram pass has not run.
        """
        if self._counts is None or self._edges is None:
            raise RuntimeError("histogram pass required before panel_bounds()")
        slot = self._slot[panel_idx]
        counts = self._counts[slot]
        edges = self._edges[slot]
        symmetric = self.symmetric[panel_idx]
        if int(counts.sum()) == 0:
            warnings.warn(
                "No finite values for colorscale calibration; using [0, 1].",
                RuntimeWarning,
            )
            low, high = 0.0, 1.0
        elif symmetric:
            v = _histogram_percentile(counts, edges, HIGH_PERCENTILE)
            low, high = -v, v
        else:
            low = _histogram_percentile(counts, edges, LOW_PERCENTILE)
            high = _histogram_percentile(counts, edges, HIGH_PERCENTILE)
        return widen_empty_range(low, high, symmetric=symmetric)


def figure_rgba(fig: Figure) -> np.ndarray:
    """
    Draw a figure on an Agg canvas and return its pixels.

    Args:
        fig: The matplotlib figure.

    Returns:
        The RGBA pixels, shape ``(height, width, 4)``.
    """
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def fitted_label(fig: Figure, text: str, max_px: float) -> tuple[str, float]:
    """
    Fit a label to a width on a figure.

    The text is drawn bold at :data:`LABEL_MAX_PT`. It shrinks to :data:`LABEL_MIN_PT`
    if it is wider than ``max_px``. If it is still wider, the function cuts it and ends
    it in ``…``. The cut never falls inside a ``$...$`` formula. A bar too narrow for
    even that gets an empty string.

    Args:
        fig: The matplotlib figure that measures the text.
        text: The label.
        max_px: Largest width, in pixels.

    Returns:
        The text to draw and its font size, in points.
    """
    renderer = FigureCanvasAgg(fig).get_renderer()
    probe = fig.text(0.0, 0.0, text, fontweight="bold")

    def width(candidate: str, size: float) -> float:
        probe.set_text(candidate)
        probe.set_fontsize(size)
        return probe.get_window_extent(renderer).width

    size = LABEL_MAX_PT
    while size > LABEL_MIN_PT and width(text, size) > max_px:
        size = max(LABEL_MIN_PT, size - 0.25)
    fitted = ""
    if width(text, size) <= max_px:
        fitted = text
    else:
        for n in range(len(text) - 1, 0, -1):
            candidate = text[:n].rstrip() + "…"
            if candidate.count("$") % 2 == 0 and width(candidate, size) <= max_px:
                fitted = candidate
                break
    probe.remove()
    return fitted, size


def _make_label_bar(
    frame_width: int, labels: tuple[str, ...], cells: int
) -> np.ndarray:
    """
    A dark strip of equal cells, with a centred label in each of the first.

    Every label is fitted to its cell (:func:`fitted_label`) with :data:`LABEL_PAD_PX`
    of room on each side.

    Args:
        frame_width: Width of the strip, in pixels.
        labels: The labels, one for each of the first ``len(labels)`` cells.
        cells: Number of cells.

    Returns:
        The strip as a uint8 array ``(LABEL_BAR_PX, frame_width, 3)``.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(
        figsize=(frame_width / PX_PER_INCH, LABEL_BAR_PX / PX_PER_INCH), dpi=PX_PER_INCH
    )
    fig.patch.set_facecolor(LABEL_BACKGROUND)
    cell_px = frame_width / cells
    for i, label in enumerate(labels):
        text, size = fitted_label(fig, label, cell_px - 2 * LABEL_PAD_PX)
        fig.text(
            (i + 0.5) / cells,
            0.5,
            text,
            ha="center",
            va="center",
            color="white",
            fontsize=size,
            fontweight="bold",
        )
    img = figure_rgba(fig)[:, :, :3]
    plt.close(fig)
    result = np.full((LABEL_BAR_PX, frame_width, 3), LABEL_GREY, dtype=np.uint8)
    h_c = min(img.shape[0], LABEL_BAR_PX)
    w_c = min(img.shape[1], frame_width)
    result[:h_c, :w_c] = img[:h_c, :w_c]
    return result


def resolve_linear_panel_tile_rows(
    height: int,
    width: int,
    n_panels: int,
    *,
    tile_rows: int | None = None,
) -> int:
    """
    Choose the number of panel rows for a padding-free single-strip layout.

    When ``tile_rows`` is ``None``, the panels stack along the shorter spatial
    dimension. Each field then keeps the domain aspect ratio.

    - ``width >= height`` (landscape cells): one column, ``n_panels`` rows.
    - ``height > width`` (portrait cells): one row, ``n_panels`` columns.

    Args:
        height: Height of one panel, in cells.
        width: Width of one panel, in cells.
        n_panels: Number of panels, at least 1.
        tile_rows: Requested number of rows. The function clips it to ``[1, n_panels]``.

    Returns:
        The number of rows.

    Raises:
        ValueError: If ``n_panels`` is not positive.
    """
    if n_panels <= 0:
        raise ValueError(f"n_panels must be positive, got {n_panels}")
    if tile_rows is not None:
        return max(1, min(tile_rows, n_panels))
    if width >= height:
        return n_panels
    return 1


def panel_upscale(panel_width: int, n_cols: int) -> int:
    """
    Return the factor by which each cell of a panel is repeated along both axes.

    It is the smallest factor that makes the panel at least :data:`MIN_PANEL_PX` wide.
    The function lowers it, to 1 at the least, so that ``n_cols`` panels side by side
    stay within :data:`MAX_FRAME_PX`.

    Args:
        panel_width: Width of one panel, in cells.
        n_cols: Number of panels side by side.

    Returns:
        The factor, at least 1.
    """
    wanted = -(-MIN_PANEL_PX // panel_width)
    allowed = max(1, MAX_FRAME_PX // (n_cols * panel_width))
    return min(wanted, allowed)


def _annotate_frame(
    frame: np.ndarray,
    labels: Sequence[str],
    *,
    nrows: int,
    ncols: int,
    header: str | None,
    make_bar: Callable[[int, tuple[str, ...], int], np.ndarray],
) -> np.ndarray:
    """
    Put a header bar above a tiled frame and a label bar above each row of panels.

    ``make_bar(width, labels, cells)`` renders one bar. A caller that annotates many
    frames passes a memoised one.

    Returns:
        The frame with the bars stacked in.
    """
    parts: list[np.ndarray] = []
    if header is not None:
        parts.append(make_bar(frame.shape[1], (header,), 1))
    for row, row_frame in enumerate(np.split(frame, nrows)):
        row_labels = tuple(labels[row * ncols : (row + 1) * ncols])
        if row_labels:
            parts.append(make_bar(frame.shape[1], row_labels, ncols))
        parts.append(row_frame)
    return np.vstack(parts)


def _render_single_frame(
    frame: np.ndarray,
    low: float,
    high: float,
    cmap: str,
    grayscale: bool = False,
    symmetric: bool = False,
) -> np.ndarray:
    """Colorize a single ``(H, W)`` frame using explicit normalization bounds."""
    import matplotlib.pyplot as plt  # lazy import to avoid hard dependency

    span = high - low
    if span == 0:
        span = 1.0
    nan_fill = 0.5 if symmetric else 0.0
    x = (frame - low) / span
    x = np.clip(x, 0.0, 1.0)
    x = np.nan_to_num(x, nan=nan_fill)
    if grayscale:
        ch = (x * 255).astype(np.uint8)
        return np.stack([ch, ch, ch], axis=-1)
    cm = plt.get_cmap(cmap)
    rgba = cm(x)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def _tile_rgb_chw(
    rgb_chw: np.ndarray, tile_rows: int = 1
) -> tuple[np.ndarray, int, int]:
    """Tile one timestep ``(C, H, W, 3)`` into ``(rows*H, cols*W, 3)``."""
    c, h, w, _ = rgb_chw.shape
    rows = max(1, min(tile_rows, c))
    cols = int(np.ceil(c / rows))
    pad = rows * cols - c
    if pad:
        fill_rgb = np.zeros(3, dtype=np.uint8)
        pad_block = np.broadcast_to(fill_rgb, (pad, h, w, 3))
        rgb_chw = np.concatenate([rgb_chw, pad_block], axis=0)
    rgb_rchwc = rgb_chw.reshape(rows, cols, h, w, 3)
    rgb_rhcw3 = rgb_rchwc.transpose(0, 2, 1, 3, 4)
    return rgb_rhcw3.reshape(rows * h, cols * w, 3), rows, cols


def _render_panel_timestep(
    slabs_chw: np.ndarray,
    panel_bounds: np.ndarray,
    *,
    panel_cmaps: Sequence[str],
    panel_symmetric: Sequence[bool],
    grayscale: bool = False,
) -> np.ndarray:
    """Colorize ``(C, H, W)`` slabs to ``(C, H, W, 3)`` uint8, one map per panel."""
    bounds = np.asarray(panel_bounds, dtype=float)
    rgb = np.stack(
        [
            _render_single_frame(
                slabs_chw[c],
                bounds[c, 0],
                bounds[c, 1],
                cmap=panel_cmaps[c],
                grayscale=grayscale,
                symmetric=panel_symmetric[c],
            )
            for c in range(slabs_chw.shape[0])
        ],
        axis=0,
    )
    return rgb


_MACRO_BLOCK = 16


def _pad_to_macro_block(frame: np.ndarray) -> np.ndarray:
    """Replicate the edge rows / columns so both sides are multiples of 16."""
    pad_h = -frame.shape[0] % _MACRO_BLOCK
    pad_w = -frame.shape[1] % _MACRO_BLOCK
    if not (pad_h or pad_w):
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


class IncrementalVideoWriter:
    """
    Append RGB frames to an mp4 or a gif, without the full rollout in memory.

    The writer pads an mp4 frame to a multiple of 16 in both dimensions, the macro-block
    size. Without the padding the encoder would resample the frame. A gif keeps every
    pixel and shows each frame for ``1000 / fps`` ms. A ``.gif`` suffix selects a gif.
    Any other suffix selects an mp4. The writer creates the parent directory.

    Args:
        out_path: Output file.
        fps: Frames per second.

    Attributes:
        path: The output file.
    """

    def __init__(self, out_path: Path | str, *, fps: int = 30) -> None:
        import imageio.v2 as imageio

        self.path = Path(out_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._pad = self.path.suffix.lower() != ".gif"
        if self._pad:
            self._writer = imageio.get_writer(
                self.path,
                fps=fps,
                codec="libx264",
                output_params=["-crf", str(MP4_CRF)],
            )
        else:
            self._writer = imageio.get_writer(
                self.path, mode="I", duration=1000.0 / fps, loop=0
            )

    def append(self, frame: np.ndarray) -> None:
        """
        Append one frame.

        Args:
            frame: RGB frame, shape ``(H, W, 3)``. The writer converts it to uint8.
        """
        rgb = np.asarray(frame, dtype=np.uint8)
        self._writer.append_data(_pad_to_macro_block(rgb) if self._pad else rgb)

    def close(self) -> None:
        """Close the file."""
        self._writer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class PanelVideoSummary(TypedDict):
    """
    What :func:`stream_panel_video` encoded.

    Attributes:
        n_frames: Number of time indices encoded.
        n_panels: Number of panels in each frame.
        spatial_shape: Height and width of one slab, in cells.
        panel_bounds: Colour limits ``(low, high)`` of each panel.
        tile_rows: Number of panel rows in the frame.
    """

    n_frames: int
    n_panels: int
    spatial_shape: tuple[int, ...]
    panel_bounds: list[tuple[float, float]]
    tile_rows: int


def stream_panel_video(
    out_path: Path | str,
    *,
    time_indices: list[int] | range,
    load_slabs: Callable[[int], np.ndarray],
    panel_labels: Sequence[str],
    tile_rows: int,
    scale_groups: Sequence[int] | None = None,
    panel_symmetric: Sequence[bool | None] | None = None,
    frame_label: Callable[[int], str] | None = None,
    frame_repeat: int = 1,
    fps: int = 30,
    cmap: str | None = None,
    grayscale: bool = False,
    symmetric: bool = False,
    compose_panel_rgb: Callable[[int, np.ndarray], np.ndarray] | None = None,
    footer_rgb: Callable[[int], np.ndarray] | None = None,
    progress: VideoEncodeProgress | None = None,
) -> PanelVideoSummary:
    """
    Encode a multi-panel rollout by streaming one time index at a time.

    The function calls ``load_slabs`` three times for each time index. Two passes
    calibrate the colours and one encodes the frames. Memory does not grow with the
    number of time steps.

    Each panel is coloured by what it shows. A symmetric panel uses
    :data:`~neurde.viz.figures.scale.DIVERGING_CMAP`, with zero as the neutral colour.
    Any other panel uses :data:`~neurde.viz.figures.scale.SEQUENTIAL_CMAP`. ``cmap``
    names one map for every panel instead. A NaN is the neutral colour of a symmetric
    panel and the lowest colour of the others.

    Each frame is rendered once and written ``frame_repeat`` times. That stretches the
    duration without holding the repeats. A panel narrower than :data:`MIN_PANEL_PX` is
    drawn with every cell repeated ``panel_upscale`` times along both axes. It is a
    nearest neighbour repeat, so cells stay square blocks of unchanged colour and the
    labels and the footer stay legible. The frame never grows wider than
    :data:`MAX_FRAME_PX` by it.

    Args:
        out_path: Output file. A ``.gif`` suffix writes a gif and any other suffix an
            mp4.
        time_indices: The time indices to encode, in order.
        load_slabs: Function ``load_slabs(t_idx)`` that returns the ``(C, H, W)`` float
            slabs of that step. Row 0 of a slab is the lowest ``y``. The function draws
            it at the bottom of its panel, like ``imshow(origin="lower")``.
        panel_labels: The short static label of each panel (``<field> <role>``). The
            function draws it in a bar above the row of the panel. It uses the largest
            font that fits the panel width, and ends the label in ``…`` where even the
            smallest does not (:func:`fitted_label`).
        tile_rows: Number of panel rows in the frame. The function clips it to
            ``[1, C]``.
        scale_groups: ``scale_groups[c]`` names the colour-scale group of panel ``c``.
            Panels of one group share one ``(low, high)`` pooled over the whole video
            (see :class:`PanelStreamingCalibrator`). ``None`` gives each panel its own
            group.
        panel_symmetric: ``panel_symmetric[c]`` puts panel ``c`` on a ``[-v, v]`` scale.
            ``None`` for a panel leaves it to the data of the whole video
            (:class:`PanelStreamingCalibrator`). ``None`` for the argument uses
            ``symmetric`` for every panel.
        frame_label: Function ``frame_label(t)`` that returns the text of the header bar
            across the top of frame ``t``, with ``0 <= t < len(time_indices)``. The
            function calls it once for each frame and fits the text as for a panel
            label. ``None`` adds no header.
        frame_repeat: Number of times the encoder writes each frame, at least 1.
        fps: Frames per second.
        cmap: One matplotlib colormap name for every panel. ``None`` chooses by
            symmetry.
        grayscale: Whether to draw grey levels and not a colormap.
        symmetric: Whether every panel is symmetric when ``panel_symmetric`` is
            ``None``.
        compose_panel_rgb: Function that takes the time index of the frame and the
            ``(H, W, 3)`` uint8 colours of a panel, and returns the panel, after the
            colormap and before the upscale. It can change the input in place.
        footer_rgb: Function ``footer_rgb(frame_width)`` that returns an ``(H, W, 3)``
            strip, such as an overlay legend. The function stacks it under the annotated
            frame.
        progress: Reporter of the phases. ``None`` reports nothing.

    Returns:
        What the function encoded.

    Raises:
        ValueError: If ``time_indices`` is empty. If ``frame_repeat`` is below 1. If
            ``load_slabs`` does not return ``(C, H, W)``. If ``panel_labels`` does not
            have one label for each panel. If ``footer_rgb`` does not return a strip of
            the frame width.
    """
    indices = list(time_indices)
    if not indices:
        raise ValueError("time_indices must be non-empty")
    if frame_repeat < 1:
        raise ValueError(f"frame_repeat must be at least 1, got {frame_repeat}")
    progress = progress or VideoEncodeProgress(None, every_n=1)

    first = np.asarray(load_slabs(indices[0]), dtype=np.float64)
    if first.ndim != 3:
        raise ValueError(f"load_slabs must return (C, H, W); got {first.shape}")
    n_panels, height, width = first.shape
    if len(panel_labels) != n_panels:
        raise ValueError(f"Expected {n_panels} panel labels, got {len(panel_labels)}")

    calibrator = PanelStreamingCalibrator(
        n_panels,
        scale_groups=scale_groups,
        panel_symmetric=panel_symmetric or [symmetric] * n_panels,
    )
    progress.start_phase("colorscale min/max", len(indices))
    for step, t_idx in enumerate(indices, start=1):
        slabs = np.asarray(load_slabs(t_idx), dtype=np.float64)
        for c in range(n_panels):
            calibrator.observe_minmax(c, slabs[c])
        progress.tick(step)
    calibrator.begin_histogram_pass()
    progress.start_phase("colorscale histogram", len(indices))
    for step, t_idx in enumerate(indices, start=1):
        slabs = np.asarray(load_slabs(t_idx), dtype=np.float64)
        for c in range(n_panels):
            calibrator.observe_histogram(c, slabs[c])
        progress.tick(step)
    bounds_list = [calibrator.panel_bounds(c) for c in range(n_panels)]
    panel_cmaps = [
        cmap or (DIVERGING_CMAP if sym else SEQUENTIAL_CMAP)
        for sym in calibrator.symmetric
    ]

    panel_bounds = np.asarray(bounds_list, dtype=np.float64)
    layout_rows = max(1, min(tile_rows, n_panels))
    layout_cols = int(np.ceil(n_panels / layout_rows))
    label_bar = functools.lru_cache(maxsize=64)(_make_label_bar)
    upscale = panel_upscale(width, layout_cols)

    progress.start_phase("encode", len(indices))
    with IncrementalVideoWriter(out_path, fps=fps) as writer:
        for step, t_idx in enumerate(indices, start=1):
            slabs = np.asarray(load_slabs(t_idx), dtype=np.float64)
            rgb_chw = _render_panel_timestep(
                slabs,
                panel_bounds,
                panel_cmaps=panel_cmaps,
                panel_symmetric=calibrator.symmetric,
                grayscale=grayscale,
            )
            if compose_panel_rgb is not None:
                for c in range(n_panels):
                    rgb_chw[c] = np.asarray(
                        compose_panel_rgb(t_idx, rgb_chw[c]), dtype=np.uint8
                    )
            if upscale > 1:
                rgb_chw = rgb_chw.repeat(upscale, axis=1).repeat(upscale, axis=2)
            tiled, _, _ = _tile_rgb_chw(rgb_chw[:, ::-1], tile_rows=layout_rows)
            annotated = _annotate_frame(
                tiled,
                panel_labels,
                nrows=layout_rows,
                ncols=layout_cols,
                header=None if frame_label is None else frame_label(step - 1),
                make_bar=label_bar,
            )
            if footer_rgb is not None:
                foot = np.asarray(footer_rgb(annotated.shape[1]), dtype=np.uint8)
                if foot.ndim != 3 or foot.shape[1] != annotated.shape[1]:
                    raise ValueError(
                        f"footer_rgb must return (H, {annotated.shape[1]}, 3); "
                        f"got {foot.shape}"
                    )
                annotated = np.vstack([annotated, foot])
            for _ in range(frame_repeat):
                writer.append(annotated)
            progress.tick(step)

    size_mb = Path(out_path).stat().st_size / 1024**2
    progress.info("Saved video: %s (%.2f MB)", out_path, size_mb)
    return {
        "n_frames": len(indices),
        "n_panels": n_panels,
        "spatial_shape": (height, width),
        "panel_bounds": bounds_list,
        "tile_rows": layout_rows,
    }
