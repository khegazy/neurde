# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``RolloutVizContext`` of a grouped rollout and the readers of display-ordered data.

The context holds the geometry and the metadata a visualization needs. The readers return a slab
or a series of a field in the order the figures draw, with the inactive cells masked. That order
is ``(ny, nx)`` for a 2-D rollout. The file also resolves which fields a request draws.

The file is separate because the snapshot, the video and the forecast code import it. The
conversion from the ``(nx, ny)`` order on disk to the display order then exists once.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from neurde.config.common.discretization import DiscretizationConfig
from neurde.grid import SpatialGrid
from neurde.io.rollout.geometry_metadata import (
    GeometryHistory,
    RecordingGeometry,
)
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.rollout.fields import (
    OBSERVABLE_FIELD_ORDER,
    TIME_CONVECTION_LABEL,
    TIME_PHYSICAL_LABEL,
    FieldPanel,
    expand_field_panels,
)


@dataclass(frozen=True)
class RolloutVizContext:
    """
    The geometry and the metadata of a grouped rollout for visualization.

    Args:
        path: The rollout file.
        dimension: The number of spatial dimensions of the rollout.
        group: The group of the case that the file records.
        n_times: The number of time slots of the file.
        discretization: The discretization that the file records.
        grid: The grid built from *discretization*.
        observable_names: The names of the observables the file records.
        geometry: The fluid, solid and blanked masks and the overlays that the frames were
            recorded with, in the order on disk, ``(nx, ny)``. An obstacle that moves has a
            different geometry in each frame.
    """

    path: Path
    dimension: int
    group: str
    n_times: int
    discretization: DiscretizationConfig
    grid: SpatialGrid
    observable_names: tuple[str, ...]
    geometry: GeometryHistory


def grid_from_discretization(
    disc: DiscretizationConfig,
    *,
    dimension: int,
) -> SpatialGrid:
    """
    Build a :class:`~neurde.grid.SpatialGrid` for visualization from stored metadata.

    If ``dimension`` is smaller than ``len(spatial.grid)``, the function uses only the leading
    ``dimension`` entries. For example, a Sod thin strip stored as 2-D has ``dimension: 1``.

    Args:
        disc: The discretization that the rollout file stores.
        dimension: The number of spatial dimensions to draw.

    Returns:
        The grid of the leading ``dimension`` axes. Its spacing is ``spatial.resolution``, or the
        cell width of the first axis when that is ``None``.

    Raises:
        ValueError: If the discretization has no spatial grid or length, if ``dimension`` is
            below 1, or if the grid or length has fewer than ``dimension`` entries.
    """
    spatial = disc.spatial
    if spatial.grid is None or spatial.length is None:
        raise ValueError("Rollout discretization attrs missing spatial grid/length")
    dim = dimension
    if dim < 1:
        raise ValueError(f"dimension must be >= 1; got {dim}")
    if len(spatial.grid) < dim or len(spatial.length) < dim:
        raise ValueError(
            f"spatial grid/length shorter than dimension={dim}: "
            f"{len(spatial.grid)}/{len(spatial.length)}"
        )
    resolution = spatial.resolution
    return SpatialGrid(
        counts=tuple(spatial.grid[:dim]),
        lengths=tuple(spatial.length[:dim]),
        dx=spatial.length[0] / spatial.grid[0] if resolution is None else resolution,
        length_unit=spatial.unit,
        spatial_type=spatial.type,
        physical_dimension=dim,
    )


def display_coordinates(ctx: RolloutVizContext) -> tuple[np.ndarray, ...]:
    """
    Return the physical cell centres along each axis of a displayed slab.

    The slab is the one that :func:`read_viz_slab` returns. The tuple is ``(x,)`` for a 1-D line
    and ``(y, x)`` for a 2-D ``(ny, nx)`` slab.

    Args:
        ctx: The context of the rollout.

    Returns:
        One array of cell centres per displayed axis, in the length unit of the grid.
    """
    return tuple(
        ctx.grid.cell_centers(
            axis, device=torch.device("cpu"), dtype=torch.float64
        ).numpy()
        for axis in reversed(range(ctx.dimension))
    )


def as_1d_profile(slab: np.ndarray, *, field: str = "") -> np.ndarray:
    """
    Reduce a reader slab to a 1-D line for Sod-style strips.

    A 2-D slab gives its row at the middle of the second axis. A 3-D slab gives its line at the
    middle of the last two axes.

    Args:
        slab: The slab from the reader, shape ``(*spatial)`` with at most three axes.
        field: The field name, for the error message.

    Returns:
        The line as a float64 array.

    Raises:
        ValueError: If the slab has more than three axes.
    """
    arr = np.asarray(slab, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr[:, arr.shape[1] // 2]
    if arr.ndim == 3:
        return arr[:, :, arr.shape[2] // 2]
    raise ValueError(f"Cannot plot field {field!r} with shape {arr.shape} as 1D")


def as_1d_series(series: np.ndarray, *, field: str = "") -> np.ndarray:
    """
    Reduce a reader series to a 1-D line per time for animation.

    Args:
        series: The series from the reader, shape ``(T, *spatial)`` with at most three axes.
        field: The field name, for the error message.

    Returns:
        The lines as a float64 array, shape ``(T, nx)``.

    Raises:
        ValueError: If the series has fewer than two or more than three axes.
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return arr[:, :, arr.shape[2] // 2]
    raise ValueError(f"Cannot plot field {field!r} series with shape {arr.shape} as 1D")


def _display_spatial_shape(ctx: RolloutVizContext) -> tuple[int, int] | None:
    """Return the ``(ny, nx)`` display shape of a 2-D rollout, else ``None``."""
    if ctx.dimension != 2:
        return None
    return (ctx.grid.counts[1], ctx.grid.counts[0])


def _align_mask_to_display(
    mask: np.ndarray,
    ctx: RolloutVizContext,
) -> np.ndarray:
    """Map a mask of disk shape ``(nx, ny)`` to the ``imshow`` shape ``(ny, nx)``."""
    arr = np.asarray(mask)
    display = _display_spatial_shape(ctx)
    if display is None or arr.ndim != 2:
        return np.ascontiguousarray(arr)
    nx = ctx.grid.counts[0]
    ny = ctx.grid.counts[1]
    if arr.shape != (nx, ny):
        raise ValueError(
            f"geometry mask shape {arr.shape} is not the disk grid {(nx, ny)}"
        )
    return np.ascontiguousarray(arr.T)


def align_recording_geometry_to_display(
    geometry: RecordingGeometry,
    ctx: RolloutVizContext,
) -> RecordingGeometry:
    """
    Transpose the masks and the overlays to the display order of a 2-D rollout.

    The display order is ``(ny, nx)``. A rollout of another dimension keeps its geometry unchanged.
    A mask whose shape is not the disk grid ``(nx, ny)`` raises a ``ValueError``.

    Args:
        geometry: The recording geometry, in the order on disk.
        ctx: The context of the rollout.

    Returns:
        The geometry with ``uint8`` masks in the display order. It is *geometry* itself when the
        rollout is not 2-D.
    """
    if ctx.dimension != 2:
        return geometry
    fluid = _align_mask_to_display(geometry.fluid, ctx)
    solid = _align_mask_to_display(geometry.solid, ctx)
    blanked = _align_mask_to_display(geometry.blanked, ctx)
    overlays = tuple(
        replace(layer, mask=_align_mask_to_display(layer.mask, ctx))
        for layer in geometry.overlays
    )
    aligned = RecordingGeometry(
        fluid=fluid.astype(np.uint8, copy=False),
        solid=solid.astype(np.uint8, copy=False),
        blanked=blanked.astype(np.uint8, copy=False),
        overlays=overlays,
    )
    aligned.validate()
    return aligned


def display_geometry(ctx: RolloutVizContext, time_index: int) -> RecordingGeometry:
    """
    Return the geometry of one frame, in the display order.

    Args:
        ctx: The context of the rollout.
        time_index: The time slot of the frame. A negative index counts from the last.

    Returns:
        The masks and overlays that the frame was recorded with, as
        :func:`align_recording_geometry_to_display` returns them.
    """
    slot = time_index if time_index >= 0 else ctx.n_times + time_index
    return align_recording_geometry_to_display(ctx.geometry.at(slot), ctx)


def apply_inactive_mask(
    slab: np.ndarray,
    fluid_mask: np.ndarray,
) -> np.ndarray:
    """
    Set the inactive cells, ``~fluid``, to NaN for heatmaps and videos.

    Args:
        slab: The field, shape ``(ny, nx)`` or ``(T, ny, nx)``.
        fluid_mask: The fluid mask, shape ``(ny, nx)``, or ``(T, ny, nx)`` for a series
            whose mask changes from frame to frame. A true entry marks an active cell.

    Returns:
        A float64 copy of *slab* with NaN in the inactive cells.

    Raises:
        ValueError: If *slab* has neither two nor three axes.
    """
    out = np.asarray(slab, dtype=np.float64).copy()
    inactive = ~np.asarray(fluid_mask, dtype=bool)
    if out.ndim == 2:
        out[inactive] = np.nan
        return out
    if out.ndim == 3:
        if inactive.ndim == 2:
            out[:, inactive] = np.nan
        else:
            out[inactive] = np.nan
        return out
    raise ValueError(f"Cannot apply inactive mask to array shape {out.shape}")


def read_viz_slab(
    reader: GroupedRolloutReader,
    field: str,
    time_index: int,
    ctx: RolloutVizContext,
    *,
    sim: int = 0,
    channel: int = 0,
    mask_inactive: bool = True,
) -> np.ndarray:
    """
    Load one spatial slab for visualization.

    A 2-D snapshot or video draws ``(ny, nx)`` slabs with row 0 at the lowest ``y``. Every solver
    stores slabs in the physical order ``(nx, ny)``, so the function transposes a full-grid slab for
    display. It returns a slab that is not full-grid, such as an isothermal ``(1, 1)`` temperature,
    unchanged. A 1-D rollout gives a line.

    Args:
        reader: The open reader of the rollout.
        field: The observable name.
        time_index: The time slot to read.
        ctx: The context of the rollout.
        sim: The simulation index in the file.
        channel: The component of a vector field.
        mask_inactive: Whether to set the inactive cells of a 2-D full-grid slab to NaN.

    Returns:
        The slab as a contiguous array.
    """
    slab = reader.read_slab(field, time_index, sim=sim, channel=channel)
    if ctx.dimension == 1:
        return np.ascontiguousarray(as_1d_profile(slab, field=field))
    arr = np.asarray(slab)
    if ctx.dimension == 2:
        nx = ctx.grid.counts[0]
        ny = ctx.grid.counts[1]
        if arr.shape == (nx, ny):
            arr = arr.T
        if mask_inactive:
            fluid = display_geometry(ctx, time_index).fluid
            if arr.shape == fluid.shape:
                arr = apply_inactive_mask(arr, fluid)
    return np.ascontiguousarray(arr)


def read_viz_field_series(
    reader: GroupedRolloutReader,
    field: str,
    ctx: RolloutVizContext,
    *,
    sim: int = 0,
    channel: int = 0,
    mask_inactive: bool = True,
) -> np.ndarray:
    """
    Load the series of one field over all time slots for visualization.

    A 1-D rollout gives ``(T, nx)``. For a 2-D rollout the function swaps the last two axes of a
    full-grid series to the display order ``(ny, nx)``. It then applies the mask of the inactive
    cells.

    Args:
        reader: The open reader of the rollout.
        field: The observable name.
        ctx: The context of the rollout.
        sim: The simulation index in the file.
        channel: The component of a vector field.
        mask_inactive: Whether to set the inactive cells of a 2-D full-grid series to NaN.

    Returns:
        The series, with time on the first axis.
    """
    series = reader.read_field_series(field, sim=sim, channel=channel)
    if ctx.dimension == 1:
        return as_1d_series(series, field=field)
    arr = np.asarray(series)
    if ctx.dimension == 2 and arr.ndim >= 3:
        nx = ctx.grid.counts[0]
        ny = ctx.grid.counts[1]
        # series: (T, *spatial) or (T, ...) — last two axes are spatial
        if arr.shape[-2:] == (nx, ny):
            arr = np.swapaxes(arr, -2, -1)
        if mask_inactive:
            fluid = display_geometry(ctx, 0).fluid
            if arr.ndim >= 3 and arr.shape[-2:] == fluid.shape:
                if ctx.geometry.moves:
                    fluid = np.stack(
                        [display_geometry(ctx, t).fluid for t in range(arr.shape[0])]
                    )
                arr = apply_inactive_mask(arr, fluid)
    return arr


def read_plot_time_axis(reader: GroupedRolloutReader) -> tuple[np.ndarray, str]:
    """
    Read the time axis for plots, preferring convective time when the file records it.

    A producer with no convection reference falls back to the physical elapsed time, labelled
    plain ``t``.

    Args:
        reader: The open reader of the rollout.

    Returns:
        The time values and their axis label.
    """
    try:
        return reader.read_time_values(channel="convection"), TIME_CONVECTION_LABEL
    except KeyError:
        return reader.read_time_values(channel="physical"), TIME_PHYSICAL_LABEL


def load_rollout_context(reader: GroupedRolloutReader) -> RolloutVizContext:
    """
    Build the visualization context from an open grouped reader.

    Args:
        reader: The open reader of the rollout.

    Returns:
        The context of the rollout.

    Raises:
        KeyError: If the file lacks the geometry masks ``fluid``, ``solid`` and ``blanked``.
    """
    meta = reader.meta()
    try:
        geometry = reader.read_geometry_history()
    except KeyError as exc:
        raise KeyError(
            f"rollout {meta.path} missing required geometry/masks "
            f"(fluid/solid/blanked); re-simulate with current gather writers"
        ) from exc
    return RolloutVizContext(
        path=meta.path,
        dimension=meta.dimension,
        group=meta.reference.group,
        n_times=meta.n_times,
        discretization=meta.discretization,
        grid=grid_from_discretization(
            meta.discretization,
            dimension=meta.dimension,
        ),
        observable_names=meta.contents.observables,
        geometry=geometry,
    )


def expected_spatial_slab_shape(
    discretization: DiscretizationConfig,
    *,
    dimension: int,
) -> tuple[int, ...]:
    """
    Return the spatial slab shape of one time index in the physical order, ``(nx, ny)``.

    Args:
        discretization: The discretization of the rollout.
        dimension: The number of spatial dimensions of the rollout.

    Returns:
        ``(nx,)`` for a 1-D rollout and ``(nx, ny)`` otherwise.

    Raises:
        ValueError: If the discretization has no spatial grid.
    """
    spatial = discretization.spatial
    if spatial.grid is None:
        raise ValueError("Discretization missing spatial grid")
    if dimension == 1 or len(spatial.grid) == 1:
        return (spatial.grid[0],)
    return (spatial.grid[0], spatial.grid[1])


def filter_fields_matching_spatial_grid(
    fields: Sequence[FieldPanel],
    reader: GroupedRolloutReader,
    *,
    dimension: int,
    discretization: DiscretizationConfig,
    sim: int = 0,
    time_index: int = 0,
) -> tuple[FieldPanel, ...]:
    """
    Drop the fields whose slabs are not full-grid spatial arrays.

    An isothermal weakly compressible rollout stores ``temperature`` as a constant ``(1, 1)`` slab,
    while the dynamics fields span the mesh. A rollout with fewer than two dimensions keeps every
    field. A field that the file cannot read at *time_index* is dropped.

    Args:
        fields: The panels to filter.
        reader: The open reader of the rollout.
        dimension: The number of spatial dimensions of the rollout.
        discretization: The discretization of the rollout.
        sim: The simulation index in the file.
        time_index: The time slot to read.

    Returns:
        The panels whose slab has the full-grid shape.

    Raises:
        ValueError: If no panel has the full-grid shape.
    """
    if dimension < 2:
        return tuple(fields)
    expected = expected_spatial_slab_shape(discretization, dimension=dimension)
    kept: list[FieldPanel] = []
    for panel in fields:
        try:
            slab = reader.read_slab(
                panel.field, time_index, sim=sim, channel=panel.channel
            )
        except (KeyError, IndexError, ValueError):
            continue
        if np.asarray(slab).shape == expected:
            kept.append(panel)
    if not kept:
        raise ValueError(
            f"No 2D panel fields match spatial grid shape {expected}; "
            f"candidates were {sorted({p.name for p in fields})}"
        )
    return tuple(kept)


def all_plottable_fields(
    observable_names: tuple[str, ...] | list[str],
    *,
    dimension: int,
) -> tuple[FieldPanel, ...]:
    """
    Expand the keys of the grouped ``observables/`` into plot panels.

    A vector field, such as ``velocity`` or ``magnetic_field``, becomes one panel per spatial
    component when ``dimension >= 2``. The result includes ``pressure`` only when the file stores
    it. The function does not derive it from the density and the temperature. The macroscopic
    fields come first, in the order of ``OBSERVABLE_FIELD_ORDER``, and the other observables follow in
    sorted order.

    Args:
        observable_names: The observable names that the file records.
        dimension: The number of spatial dimensions of the rollout.

    Returns:
        The panels to draw.
    """
    obs = set(observable_names)
    names: list[str] = []

    def add(name: str) -> None:
        if name not in names:
            names.append(name)

    for name in OBSERVABLE_FIELD_ORDER:
        if name in obs:
            add(name)
    for name in sorted(obs):
        add(name)
    return expand_field_panels(names, dimension=dimension)


def resolve_plottable_fields(
    fields: Sequence[str | FieldPanel] | None,
    *,
    dimension: int,
    observable_names: tuple[str, ...],
    reader: GroupedRolloutReader | None = None,
    discretization: DiscretizationConfig | None = None,
    sim: int = 0,
    time_index: int = 0,
) -> tuple[FieldPanel, ...]:
    """
    Return the panels to draw: the requested *fields* expanded, or every observable.

    The expansion follows :func:`~neurde.viz.rollout.fields.expand_field_panels`. Without *fields*,
    the function leaves out a non-spatial observable silently. A requested field that the file does
    not record raises a ``ValueError`` that lists what is available. So does a requested field that
    is not a full-grid spatial array, when *reader* and *discretization* are given.

    Args:
        fields: The field names or panels to draw. ``None`` or empty selects every observable.
        dimension: The number of spatial dimensions of the rollout.
        observable_names: The observable names that the file records.
        reader: The open reader, used to test the shape of the slabs. ``None`` skips the test.
        discretization: The discretization of the rollout. ``None`` skips the shape test.
        sim: The simulation index in the file.
        time_index: The time slot to read for the shape test.

    Returns:
        The panels to draw.

    Raises:
        ValueError: If a requested field is not recorded or not full-grid, or if the file
            records no observable and *fields* is empty.
    """
    if fields:
        resolved = expand_field_panels(fields, dimension=dimension)
        absent = sorted({p.field for p in resolved} - set(observable_names))
        if absent:
            raise ValueError(
                f"fields {absent} are not recorded in the rollout; available: "
                f"{sorted(observable_names)}"
            )
    elif observable_names:
        resolved = all_plottable_fields(observable_names, dimension=dimension)
    else:
        raise ValueError("No observable keys found in rollout file")
    if reader is not None and discretization is not None:
        drawable = filter_fields_matching_spatial_grid(
            resolved,
            reader,
            dimension=dimension,
            discretization=discretization,
            sim=sim,
            time_index=time_index,
        )
        skipped = [p for p in resolved if p not in drawable]
        if fields and skipped:
            raise ValueError(
                f"fields {sorted({p.name for p in skipped})} are not full-grid "
                f"spatial arrays in the rollout; available: "
                f"{sorted({p.name for p in drawable})}"
            )
        resolved = drawable
    return resolved
