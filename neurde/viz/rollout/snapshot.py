# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The static snapshots of grouped rollout files.

A snapshot draws one time index. A 1-D rollout gives line panels with the analytic reference
behind them. A 2-D rollout gives a grid of field heatmaps, or the prediction, target and
difference of the fields that the analytic reference also holds.

The file is separate from ``neurde.viz.rollout.video`` because a snapshot hands one figure
to a backend and a video streams frames to an encoder. ``video`` imports the analytic reference
loader from here, and ``neurde.viz.rollout.run_from_config`` imports ``render_snapshot``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurde.config.components.plots import PlotRolloutStaticConfig
from neurde.fields.constants import VECTOR_OBSERVABLES
from neurde.io.rollout.attrs import GAMMA_ATTR, GROUP_ATTR
from neurde.io.rollout.read.fields import resolve_time_index
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.reference.group import (
    sample_group_field_reference,
    sample_group_reference,
)
from neurde.viz.figures.backends.base import Backend, save_figure
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.snapshot import (
    field_snapshot_figure,
    line_snapshot_figure,
)
from neurde.viz.figures.spec import FigureSpec
from neurde.viz.rollout.context import (
    RolloutVizContext,
    display_geometry,
    load_rollout_context,
    read_plot_time_axis,
    read_viz_slab,
)
from neurde.viz.rollout.fields import FieldPanel


def load_analytic_reference(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    *,
    time_index: int = -1,
    strict: bool = False,
) -> dict[str, torch.Tensor] | None:
    """
    Sample ``simulations/<group>/reference.py`` for this rollout time index.

    The function returns ``None`` when the group has no reference module, the case id is
    unsupported, ``t <= 0``, or the file did not record the pressure. The pressure is needed for 1-D
    overlays. The sample is a function of the physical elapsed time, so it never reads the
    convective axis.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        time_index: The time slot to sample. ``-1`` is the last.
        strict: Whether to raise for a missing rollout property and not return ``None``. The
            properties are a 1-D rollout, the ``group`` and ``gamma`` reference attributes, and the
            recorded pressure.

    Returns:
        The reference fields by observable name, or ``None``.

    Raises:
        ValueError: If *strict* is true and the rollout is not 1-D, lacks the ``group`` or
            ``gamma`` reference attribute, or does not record the pressure.
    """
    if ctx.dimension != 1:
        if strict:
            raise ValueError("Analytic reference overlays are only for 1D rollouts")
        return None
    meta = reader.meta()
    ref_attrs = meta.reference
    if not ref_attrs.group:
        if strict:
            raise ValueError(f"Rollout missing reference attr '{GROUP_ATTR}'")
        return None
    if ref_attrs.gamma != ref_attrs.gamma:  # NaN
        if strict:
            raise ValueError(f"Rollout missing reference attr '{GAMMA_ATTR}'")
        return None
    if "pressure" not in meta.contents.observables:
        msg = (
            "Analytic overlay requires observables/pressure on the rollout; "
            "record pressure at gather time (do not derive ρT at read)."
        )
        if strict:
            raise ValueError(msg)
        return None
    t_idx = resolve_time_index(meta.n_times, time_index)
    x = ctx.grid.cell_centers(0, device=torch.device("cpu"), dtype=torch.float64)
    # The exact solution is a function of PHYSICAL elapsed time (self-similar in x/t),
    # so it never reads the convective axis.
    times = reader.read_time_values(channel="physical")
    t = float(times[t_idx])
    case_id = ref_attrs.case_id or "default"
    kwargs: dict[str, float] = {}
    # Uniform 1D mesh spacing for Sedov energy bookkeeping when needed.
    if x.numel() >= 2:
        dx = float((x[-1] - x[0]) / max(x.numel() - 1, 1))
        kwargs["dx"] = dx
    return sample_group_reference(
        ref_attrs.group,
        x,
        t,
        case_id=case_id,
        gamma=ref_attrs.gamma,
        **kwargs,
    )


def load_analytic_field_reference(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    *,
    time_index: int = -1,
) -> dict[str, torch.Tensor] | None:
    """
    Sample ``sample_field`` of ``simulations/<group>/reference.py`` at this time index.

    ``sample_field`` is the N-D mesh overlay. The function returns ``None`` when the rollout is not
    2-D or more, the group has no ``sample_field``, the case id is unsupported, or ``t <= 0``.
    :func:`load_analytic_reference` is the 1-D line overlay.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        time_index: The time slot to sample. ``-1`` is the last.

    Returns:
        The reference fields by observable name, in the physical order ``(nx, ny)``, or ``None``.
    """
    if ctx.dimension < 2:
        return None
    meta = reader.meta()
    ref_attrs = meta.reference
    if not ref_attrs.group:
        return None
    t_idx = resolve_time_index(meta.n_times, time_index)
    times = reader.read_time_values(channel="physical")
    t = float(times[t_idx])
    case_id = ref_attrs.case_id or "default"
    coordinates = [
        ctx.grid.cell_centers(axis, device=torch.device("cpu"), dtype=torch.float64)
        for axis in range(ctx.dimension)
    ]
    return sample_group_field_reference(
        ref_attrs.group, coordinates, t, case_id=case_id, gamma=ref_attrs.gamma
    )


def build_snapshot_dict(
    reader: GroupedRolloutReader,
    *,
    time_index: int = -1,
) -> dict[str, Any]:
    """
    Build the snapshot dict that :mod:`neurde.viz.figures.build.snapshot` draws.

    The dict holds ``x``, ``t``, ``time_label``, ``group`` and ``nx``. It holds ``case_id`` when the
    file records one. A 2-D rollout adds ``y`` and ``ny``. Each observable of the file is an entry.
    A vector observable of a 2-D rollout stacks its components on the first axis.

    Args:
        reader: The open reader of the rollout.
        time_index: The time slot to read. ``-1`` is the last.

    Returns:
        The snapshot dict.
    """
    ctx = load_rollout_context(reader)
    meta = reader.meta()
    t_idx = resolve_time_index(meta.n_times, time_index)
    dtype = torch.float64
    device = torch.device("cpu")
    x = ctx.grid.cell_centers(0, device=device, dtype=dtype)
    times, time_label = read_plot_time_axis(reader)
    obs = tuple(meta.contents.observables)

    def _load(name: str, channel: int = 0) -> torch.Tensor:
        return torch.tensor(read_viz_slab(reader, name, t_idx, ctx, channel=channel))

    result: dict[str, Any] = {
        "x": x,
        "t": float(times[t_idx]),
        "time_label": time_label,
        "group": ctx.group,
        "nx": ctx.grid.counts[0],
    }
    if meta.reference.case_id:
        result["case_id"] = meta.reference.case_id
    if ctx.dimension >= 2:
        result["y"] = ctx.grid.cell_centers(1, device=device, dtype=dtype)
        result["ny"] = ctx.grid.counts[1]

    for name in obs:
        if name in VECTOR_OBSERVABLES and ctx.dimension >= 2:
            components = [_load(name, c) for c in range(ctx.dimension)]
            result[name] = torch.stack(components, dim=0)
        else:
            result[name] = _load(name)

    return result


def snapshot_output_path(
    base: Path,
    *,
    time_index: int,
    n_outputs: int,
) -> Path:
    """
    Return the output path of one snapshot.

    Args:
        base: The path of a single output.
        time_index: The time slot of the snapshot.
        n_outputs: The number of snapshots that the run writes.

    Returns:
        *base* when the run writes one snapshot. Otherwise *base* with the suffix
        ``_ti<time_index>``, with the index padded to four digits, before the extension.
    """
    if n_outputs <= 1:
        return base
    return base.with_name(f"{base.stem}_ti{time_index:04d}{base.suffix}")


def field_comparison_snapshot_figure(
    reader: GroupedRolloutReader,
    ctx: RolloutVizContext,
    reference: dict[str, torch.Tensor],
    *,
    time_index: int = -1,
) -> FigureSpec | None:
    """
    Build the ``[prediction, target, difference]`` triptych of the shared fields.

    The figure comes from ``comparison_figure`` and covers every field of *reference* that the
    rollout also recorded, in the physical order ``(nx, ny)``. A vector field of *reference*
    has its components last, and the figure shows the first one. If *reference* names no field that
    the rollout stored, the function returns ``None``. :func:`render_snapshot` then falls back to
    the plain heatmap grid of each field.

    Args:
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        reference: The reference fields by observable name.
        time_index: The time slot to read. ``-1`` is the last.

    Returns:
        The figure, or ``None``.
    """
    meta = reader.meta()
    keys = [key for key in reference if key in meta.contents.observables]
    if not keys:
        return None
    t_idx = resolve_time_index(meta.n_times, time_index)
    slabs = [np.asarray(reader.read_slab(key, t_idx), dtype=np.float64) for key in keys]
    # The slab of a vector field is its first component. The reference of a vector
    # field has its components last, so the target is the same component.
    targets = [
        field.numpy().astype(np.float64)[..., 0]
        if field.ndim > slab.ndim
        else field.numpy().astype(np.float64)
        for field, slab in zip((reference[key] for key in keys), slabs, strict=True)
    ]
    return comparison_figure(
        [np.stack(slabs), np.stack(targets)], ctx.group, ComparisonOptions()
    )


def render_snapshot(
    reader: GroupedRolloutReader | Path | str,
    *,
    save_path: str | Path,
    backend: Backend,
    static: PlotRolloutStaticConfig = PlotRolloutStaticConfig(),
    time_index: int = -1,
    show_reference: bool = True,
    fields: Sequence[str | FieldPanel] | None = None,
) -> None:
    """
    Draw a static image of one rollout time index, as 1-D panels or a 2-D field grid.

    The *backend* draws the image as *static* lays it out and scales it. When
    ``simulations/<group>/reference.py`` can sample this rollout, the function draws the analytic
    overlay automatically. ``show_reference=False`` skips it. A 1-D overlay is a line behind the line
    of the solver. A 2-D overlay comes from ``sample_field``. It applies when no explicit *fields*
    are given. It replaces the plain heatmap grid by the ``[prediction, target, difference]`` triptych
    of every field that the reference and the rollout share.

    Args:
        reader: The open reader, or the path of a rollout file that the function opens.
        save_path: The file to write.
        backend: The figure backend that draws and saves the image.
        static: The layout and scale options of a static plot.
        time_index: The time slot to draw. ``-1`` is the last.
        show_reference: Whether to draw the analytic reference when one exists.
        fields: The fields to draw in a 2-D rollout. ``None`` draws every plottable field.

    Raises:
        ValueError: If *fields* is given for a 1-D rollout.
    """
    if isinstance(reader, (Path, str)):
        with GroupedRolloutReader.open(reader) as opened:
            render_snapshot(
                opened,
                save_path=save_path,
                backend=backend,
                static=static,
                time_index=time_index,
                show_reference=show_reference,
                fields=fields,
            )
        return

    ctx = load_rollout_context(reader)
    result = build_snapshot_dict(reader, time_index=time_index)
    if ctx.dimension == 1:
        if fields is not None:
            raise ValueError("fields is only supported for 2D static plots")
        reference = None
        if show_reference:
            reference = load_analytic_reference(reader, ctx, time_index=time_index)
        spec = line_snapshot_figure(result, static, reference=reference)
    else:
        spec = None
        if fields is None and show_reference and ctx.dimension == 2:
            field_reference = load_analytic_field_reference(
                reader, ctx, time_index=time_index
            )
            if field_reference is not None:
                spec = field_comparison_snapshot_figure(
                    reader, ctx, field_reference, time_index=time_index
                )
        if spec is None:
            spec = field_snapshot_figure(
                result,
                static,
                fields=fields,
                overlays=display_geometry(ctx, time_index).overlays,
            )
    save_figure(backend, spec, save_path)
