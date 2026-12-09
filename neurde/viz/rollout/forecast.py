# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The forecast comparison video of a paired rollout file.

A paired file holds ``observables/<field>/{pred,target}`` at every recorded horizon
(``neurde.io.rollout.read.paired``). One video shows, per field channel, the prediction, the
target and ``target - pred`` side by side, one frame per horizon. A horizon past the eval dataset
has no ground truth, which the file stores as NaN. The target and the difference panels of that
frame are the NaN fill.

The file stores the raw values. It does not store the offset that ``get_plot_style`` subtracts
from a perturbation field for the PNG plots of the eval (density' = density - rho_0). The video
shows the raw values, and the difference does not depend on the offset. Like the forecast plots
of the eval, the video draws no geometry mask.

The file is separate from ``neurde.viz.rollout.video`` because it reads a paired file, which has
a layout of its own, and not a grouped one. It reuses the encoders of ``video`` and of
``neurde.viz.video``. The eval reaches it through ``neurde.viz.rollout.run_from_config``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from neurde.io.rollout.layout import PairedSide
from neurde.io.rollout.read.paired import PairedRolloutReader
from neurde.viz.figures.scale import is_signed
from neurde.viz.figures.spec import PREDICTION, TARGET
from neurde.viz.rollout.context import (
    as_1d_profile,
    expected_spatial_slab_shape,
    grid_from_discretization,
    resolve_plottable_fields,
)
from neurde.viz.rollout.fields import (
    TIME_CONVECTION_LABEL,
    TIME_PHYSICAL_LABEL,
    FieldPanel,
    field_panel_title,
)
from neurde.viz.rollout.video import stream_line_video
from neurde.viz.video import (
    VideoEncodeProgress,
    resolve_linear_panel_tile_rows,
    stream_panel_video,
)

_PRED, _TARGET, _DIFFERENCE = "pred", "target", "target-pred"


def forecast_time_indices(reader: PairedRolloutReader, stride: int) -> list[int]:
    """
    Return every ``stride``-th recorded horizon of the forecast.

    Args:
        reader: The open reader of the paired file.
        stride: The step between the horizons. A value below 1 counts as 1.

    Returns:
        The indices of the chosen horizons, ascending, from 0.
    """
    return list(range(0, reader.meta().n_times, max(1, stride)))


def render_forecast_video(
    reader: PairedRolloutReader,
    out_path: Path | str,
    *,
    fields: Sequence[str] | None = None,
    fps: int = 30,
    stride: int = 1,
    frame_repeat: int = 1,
    tile_rows: int | None = None,
    cmap: str | None = None,
    grayscale: bool = False,
    symmetric: bool = False,
    progress: VideoEncodeProgress | None = None,
) -> tuple[int, ...]:
    """
    Encode the paired forecast as one video.

    *fields* names the observables to show. A ``grad:<field>`` request raises. A 2-D frame has a row
    per field channel unless *tile_rows* sets the layout. The panels of a row are ``pred``,
    ``target`` and ``target-pred``. A field with no target has the ``pred`` panel only.

    The prediction and the target of a channel share one colour scale. The meaning of the field sets
    its colours (:data:`~neurde.viz.figures.scale.FIELD_MEANING`): diverging for a signed field such
    as velocity, sequential otherwise. The difference has its own scale, symmetric about zero and
    always diverging. *cmap* names one map for every panel instead.

    The video draws slabs like the visualize app. Row 0 of a slab, the lowest ``y``, is at the
    bottom. A 1-D frame draws the prediction as a line over the target. A 2-D frame is headed
    ``dt=<record step>`` and, when the file records one, the clock of that step. Its panels are
    labelled ``<field> <role>``. A panel narrower than 160 px is upscaled by an integer factor (see
    :func:`~neurde.viz.video.stream_panel_video`).

    A 3-D forecast raises. 3-D visualisation is left to ParaView (the ParaView section of
    ``docs/utils/io.qmd``).

    Args:
        reader: The open reader of the paired file.
        out_path: The video file to write.
        fields: The observables to show. ``None`` shows all observables of the file.
        fps: The frames per second.
        stride: The step between the horizons. A value below 1 counts as 1.
        frame_repeat: The number of times the video writes each frame.
        tile_rows: The number of rows of panels in a 2-D frame. ``None`` gives a row per field
            channel when every field has a target. Otherwise the layout follows the panel shape.
        cmap: The name of one colour map for every panel. ``None`` colours by the field meaning.
        grayscale: Whether to draw in grayscale.
        symmetric: Whether to put every panel on a scale symmetric about zero.
        progress: The progress reporter of the encode. ``None`` reports nothing.

    Returns:
        The shape of the video, ``(n_frames, n_panels, height, width)`` for a 2-D forecast and
        ``(n_frames, height, width)`` for a 1-D one.

    Raises:
        ValueError: If the file has no discretization attributes or the forecast is 3-D.
            Also if a gradient field is requested or no field matches the spatial grid.
    """
    meta = reader.meta()
    if meta.discretization is None or meta.dimension is None:
        raise ValueError(f"forecast {meta.path} has no discretization attributes")
    if meta.dimension not in (1, 2):
        raise ValueError(
            f"forecast videos are 1-D or 2-D; {meta.path} is {meta.dimension}-D. "
            "3-D visualisation is left to ParaView (see the ParaView section of "
            "docs/utils/io.qmd)"
        )
    expected = expected_spatial_slab_shape(
        meta.discretization, dimension=meta.dimension
    )
    requested = resolve_plottable_fields(
        fields,
        dimension=meta.dimension,
        observable_names=meta.contents.observables,
    )
    if derived := [panel.name for panel in requested if panel.derivative is not None]:
        raise ValueError(
            f"a forecast video draws the stored prediction and target of a field, "
            f"not {derived}: gradient fields (grad:<field>) are for rollout files"
        )
    panels = tuple(
        panel
        for panel in requested
        if reader.read_at(panel.field, 0, side="pred", channel=panel.channel).shape
        == expected
    )
    if not panels:
        raise ValueError(
            f"No forecast fields match spatial grid shape {expected} in {meta.path}"
        )
    has_target = {panel: reader.has(panel.field, side="target") for panel in panels}
    time_indices = forecast_time_indices(reader, stride)

    def slab(panel: FieldPanel, t_idx: int, side: PairedSide) -> np.ndarray:
        return reader.read_at(panel.field, t_idx, side=side, channel=panel.channel)

    if meta.dimension == 1:
        x = (
            grid_from_discretization(meta.discretization, dimension=1)
            .cell_centers(0, device=torch.device("cpu"), dtype=torch.float64)
            .numpy()
        )

        def line(side: PairedSide, t_idx: int) -> dict[FieldPanel, np.ndarray]:
            return {
                panel: as_1d_profile(slab(panel, t_idx, side), field=panel.field)
                for panel in panels
                if side == _PRED or has_target[panel]
            }

        return stream_line_video(
            out_path,
            x=x,
            panels=panels,
            title=meta.path.stem,
            time_label="dt",
            time_indices=time_indices,
            time_value=lambda t_idx: float(meta.record_steps[t_idx]),
            load_series=lambda t_idx: line(_PRED, t_idx),
            load_reference=(
                (lambda t_idx: line(_TARGET, t_idx))
                if any(has_target.values())
                else None
            ),
            series=PREDICTION,
            reference=TARGET,
            fps=fps,
            frame_repeat=frame_repeat,
            progress=progress,
        )

    clock_label, clock = TIME_CONVECTION_LABEL, reader.read_clock("time_convection")
    if clock is None:
        clock_label, clock = TIME_PHYSICAL_LABEL, reader.read_clock("time")

    def frame_tag(t_idx: int) -> str:
        tag = f"dt={meta.record_steps[t_idx]}"
        return tag if clock is None else f"{tag}  {clock_label}={clock[t_idx]:.4g}"

    # Pred and target of a channel pool one colour scale; its difference has its own.
    roles: list[tuple[FieldPanel, str]] = []
    scale_groups: list[int] = []
    panel_symmetric: list[bool | None] = []
    for i, panel in enumerate(panels):
        signed = True if symmetric else is_signed(panel.field)
        for role in (_PRED, _TARGET, _DIFFERENCE) if has_target[panel] else (_PRED,):
            roles.append((panel, role))
            scale_groups.append(2 * i + (role == _DIFFERENCE))
            panel_symmetric.append(True if role == _DIFFERENCE else signed)

    def load_slabs(t_idx: int) -> np.ndarray:
        out: list[np.ndarray] = []
        for panel in panels:
            pred = slab(panel, t_idx, _PRED)
            out.append(pred.T)
            if has_target[panel]:
                target = slab(panel, t_idx, _TARGET)
                out += [target.T, (target - pred).T]
        return np.stack(out)

    titles = [f"{field_panel_title(panel)} {role}" for panel, role in roles]
    height, width = expected[1], expected[0]
    rows = tile_rows
    if rows is None and all(has_target.values()):
        rows = len(panels)
    summary = stream_panel_video(
        out_path,
        time_indices=time_indices,
        load_slabs=load_slabs,
        panel_labels=titles,
        tile_rows=resolve_linear_panel_tile_rows(
            height, width, len(roles), tile_rows=rows
        ),
        scale_groups=scale_groups,
        panel_symmetric=panel_symmetric,
        frame_label=lambda i: frame_tag(time_indices[i]),
        frame_repeat=frame_repeat,
        fps=fps,
        cmap=cmap,
        grayscale=grayscale,
        symmetric=symmetric,
        progress=progress,
    )
    return (summary["n_frames"], summary["n_panels"], *summary["spatial_shape"])
