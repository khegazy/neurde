# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The 2-D scalar heatmap, such as a cell map, as a figure spec.

It also prepares the boundary layers that the heatmap and the snapshot figures tint over
their panels.

``cell_maps.py``, ``snapshot.py`` and the rollout video code share these helpers. A
separate file lets all three share one copy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from neurde.io.rollout.geometry_metadata import BoundaryOverlay, RecordingOverlayLayer
from neurde.utils.tensor import tensor_to_numpy
from neurde.viz.figures.layout import sized_figure
from neurde.viz.figures.scale import scale_for
from neurde.viz.figures.spec import (
    MASK_LEVEL,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    Overlay,
    unit_edges,
)

type BoundaryLayers = Sequence[BoundaryOverlay] | Sequence[RecordingOverlayLayer]


def prepare_scalar_heatmap_array(field: torch.Tensor | np.ndarray) -> np.ndarray:
    """
    Collapse a tensor or array to a 2-D ``(ny, nx)`` slab.

    The function squeezes leading dimensions of size 1. For three or more dimensions, it
    takes the middle plane along the first remaining axis. A 1-D field is one row,
    ``(1, nx)``.

    Args:
        field: The tensor or array to collapse.

    Returns:
        The slab as a float64 array.

    Raises:
        ValueError: If the field is a single value.
    """
    if isinstance(field, torch.Tensor):
        arr = tensor_to_numpy(field.float())
    else:
        arr = np.asarray(field, dtype=np.float64)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = np.squeeze(arr, axis=0)
    if arr.ndim > 2:
        arr = arr[arr.shape[0] // 2]
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap after collapse; got shape {arr.shape}")
    return np.asarray(arr, dtype=np.float64)


def prepare_boundary_overlays(
    overlays: BoundaryLayers | None,
    *,
    shape: tuple[int, int],
) -> list[Overlay]:
    """
    Convert boundary layers to numpy overlays.

    The function accepts live
    :class:`~neurde.io.rollout.geometry_metadata.BoundaryOverlay` layers (a mask plus a
    ``style``). It also accepts on-disk
    :class:`~neurde.io.rollout.geometry_metadata.RecordingOverlayLayer` layers (flat
    attributes). It skips layers with an empty mask.

    Args:
        overlays: The layers, or ``None`` for none.
        shape: Shape ``(ny, nx)`` of the heatmap that the layers cover.

    Returns:
        One :class:`~neurde.viz.figures.spec.Overlay` for each layer. Its mask is
        ``True`` where the layer mask exceeds
        :data:`~neurde.viz.figures.spec.MASK_LEVEL`.

    Raises:
        TypeError: If a layer is neither a ``BoundaryOverlay`` nor a
            ``RecordingOverlayLayer``.
        ValueError: If a mask does not collapse to ``shape``.
    """
    out: list[Overlay] = []
    for layer in overlays or ():
        match layer:
            case BoundaryOverlay(mask=raw, style=style, kind=kind):
                key, label, color, hatch = (
                    style.key,
                    style.label,
                    style.color,
                    style.hatch,
                )
            case RecordingOverlayLayer(
                mask=raw, key=key, label=label, color=color, hatch=hatch, kind=kind
            ):
                pass
            case _:
                raise TypeError(
                    "a boundary layer is a BoundaryOverlay or a RecordingOverlayLayer, "
                    f"not {type(layer).__name__}"
                )
        mask = prepare_scalar_heatmap_array(raw)
        if mask.shape != shape:
            raise ValueError(
                f"overlay mask shape {mask.shape} does not match heatmap {shape}"
            )
        inside = mask > MASK_LEVEL
        if not inside.any():
            continue
        out.append(
            Overlay(
                mask=inside,
                key=key,
                label=label,
                color=color,
                hatch=hatch or None,
                kind=kind,
            )
        )
    return out


def overlay_legend(overlays: Sequence[Overlay]) -> tuple[LegendEntry, ...]:
    """
    Return one legend entry for each layer style, in order of first appearance.

    Args:
        overlays: The boundary layers.

    Returns:
        The legend entries.
    """
    entries: dict[str, LegendEntry] = {}
    for layer in overlays:
        entries.setdefault(
            layer.key,
            LegendEntry(layer.label, layer.color, "patch", hatch=layer.hatch),
        )
    return tuple(entries.values())


def heatmap_figure(
    field: torch.Tensor | np.ndarray,
    *,
    title: str = "",
    overlays: BoundaryLayers | None = None,
) -> FigureSpec:
    """
    Build a figure of one 2-D scalar field as a heatmap.

    The field is a positive quantity, such as an iteration count. It is drawn on the
    sequential map between its minimum and maximum. Boundary layers are tinted over it
    and listed in the legend.

    Args:
        field: A slab ``(ny, nx)`` (see :func:`prepare_scalar_heatmap_array`).
        title: Panel title.
        overlays: Boundary layers to tint over the heatmap, or ``None`` for none.

    Returns:
        The figure spec.
    """
    arr = prepare_scalar_heatmap_array(field)
    ny, nx = arr.shape
    prepared = tuple(prepare_boundary_overlays(overlays, shape=(ny, nx)))
    panel = HeatmapPanel(
        title=title,
        values=arr,
        x_edges=unit_edges(nx),
        y_edges=unit_edges(ny),
        scale=scale_for(False, [arr]),
        overlays=prepared,
    )
    return sized_figure(((panel,),), legend=overlay_legend(prepared))
