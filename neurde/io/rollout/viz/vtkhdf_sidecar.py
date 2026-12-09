# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The VTKHDF sidecar of a grouped HDF5 rollout, for the ParaView vtkHDFReader.

The sidecar only reads the finished file and adds a tree to it, and only HDF5 has it. It
is separate from the HDF5 writer, which imports it when ``io.viz.vtkhdf_sidecar`` is on.

The sidecar adds a ``/VTKHDF`` tree to the rollout file. HDF5 virtual datasets in it
view the ``observables/*`` arrays as VTK temporal ImageData without copying simulation
data. The rollout is written with :data:`ROLLOUT_HDF5_LIBVER`, so the HDF5 1.14 library
in VTK and ParaView can decode its compressed datasets. A virtual dataset that cannot
read its source returns the fill value, which is NaN here.

Rollout arrays are physical ``(x, y, z)`` with the last axis fastest. VTK takes the
fastest array axis as its ``i`` index. The image therefore declares its extents, origin
and spacing in reversed axis order. Its ``Direction`` matrix points ``i, j, k`` back
along the physical axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.fields import RolloutAxes
from neurde.io.rollout.attrs import (
    DISCRETIZATION_ATTR,
    ROLLOUT_STATUS_ATTR,
)
from neurde.io.rollout.contract import PARAVIEW_VTKHDF_ROLLOUT_NAME
from neurde.io.rollout.discretization_metadata import load_discretization_from_attrs
from neurde.io.rollout.layout import grouped_disk_path, time_disk_path
from neurde.io.rollout.read.paths import list_observable_keys
from neurde.io.rollout.scan import (
    allocated_time_slots,
    attr_as_str,
    recorded_time_slots,
)
from neurde.utils.layout import SPATIAL_AXIS_NAMES

Association = Literal["Cell", "Node"]
InterruptMode = Literal["partial", "skip"]

_VTKHDF_VERSION = np.array([2, 5], dtype=np.int64)


def ensure_rollout_vtkhdf_hardlink(rollout_h5: Path) -> Path:
    """
    Hard-link ``rollout.vtkhdf`` beside the grouped rollout, for ParaView.

    The canonical neurde dataset path stays ``rollout.h5``. The link is the same inode
    with an extension that VTK HDF readers accept.

    Args:
        rollout_h5: The grouped rollout file.

    Returns:
        The path of the link.

    Raises:
        FileNotFoundError: If *rollout_h5* is not a file.
    """
    source = rollout_h5.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    link = source.with_name(PARAVIEW_VTKHDF_ROLLOUT_NAME)
    if link.exists():
        if link.samefile(source):
            return link
        link.unlink()
    link.hardlink_to(source)
    return link


def _set_ascii_attr(group: h5py.Group, name: str, value: str) -> None:
    """Write a fixed-length HDF5 ASCII string attribute (vtkHDFReader requirement)."""
    encoded = value.encode("ascii")
    group.attrs.create(name, encoded, dtype=h5py.string_dtype("ascii", len(encoded)))


def _component_names(field: str, n_channels: int) -> tuple[str, ...]:
    """VTK CellData names for a multicomponent grouped observable."""
    if 1 <= n_channels <= len(SPATIAL_AXIS_NAMES):
        return tuple(f"{field}_{suffix}" for suffix in SPATIAL_AXIS_NAMES[:n_channels])
    return tuple(f"{field}_{index}" for index in range(n_channels))


def _vtkhdf_field_exports(
    name: str,
    meta: dict[str, Any],
) -> tuple[tuple[str, int | None], ...]:
    """Map one grouped observable to the VTK array names that it exports."""
    # A single-channel field exports as ``name``. A multicomponent field, such as
    # velocity or magnetic_field, exports as ``name_x``, ``name_y`` and so on.
    n_channels = int(meta["n_channels"])
    if n_channels > 1:
        return tuple(
            (component, channel)
            for channel, component in enumerate(_component_names(name, n_channels))
        )
    return ((name, None),)


@dataclass(frozen=True)
class VtkHdfSidecarConfig:
    """
    The options of `RolloutVtkHdfSidecarWriter`.

    Args:
        fields: The observables to export. `None` exports every recorded observable.
        sim: The index of the simulation to export.
        channel: The channel to export for an observable with one channel. An observable
            with more channels exports each channel as its own array.
        association: ``Cell`` writes ``CellData``. ``Node`` writes ``PointData``.
        time_stride: The step between exported recorded slots. At least 1.
        on_interrupt: ``partial`` or ``skip``. ``skip`` writes nothing for an interrupted
            rollout. ``partial`` writes the view of the recorded slots.
    """

    fields: tuple[str, ...] | None = None
    sim: int = 0
    channel: int = 0
    association: Association = "Cell"
    time_stride: int = 1
    on_interrupt: InterruptMode = "partial"


def vtkhdf_sidecar_config_from_io(
    io_config: IOConfig,
) -> VtkHdfSidecarConfig | None:
    """
    Parse the ``io.viz.vtkhdf_sidecar`` settings.

    The keys are ``vtkhdf_sidecar`` (off by default), ``fields``, ``sim`` (default 0),
    ``channel`` (default 0), ``association`` (default ``Cell``), ``time_stride``
    (default 1) and ``vtkhdf_sidecar_on_interrupt`` (default ``partial``).

    Args:
        io_config: The IO config. Its ``viz`` mapping holds the settings.

    Returns:
        The sidecar config, or `None` when the sidecar is disabled.

    Raises:
        ValueError: If ``association`` is not ``Cell`` or ``Node``, ``time_stride`` is
            below 1 or ``vtkhdf_sidecar_on_interrupt`` is not ``partial`` or ``skip``.
    """
    viz = io_config.viz
    if viz is None:
        return None
    enabled = viz.get("vtkhdf_sidecar", False)
    if not enabled:
        return None

    raw_fields = viz.get("fields")
    fields: tuple[str, ...] | None
    if raw_fields is None:
        fields = None
    elif isinstance(raw_fields, str):
        fields = (raw_fields,)
    else:
        fields = tuple(str(name) for name in raw_fields)

    association = str(viz.get("association", "Cell"))
    if association not in ("Cell", "Node"):
        raise ValueError(
            f"io.viz.association must be 'Cell' or 'Node'; got {association!r}"
        )

    time_stride = int(viz.get("time_stride", 1))
    if time_stride < 1:
        raise ValueError(f"io.viz.time_stride must be >= 1; got {time_stride}")

    on_interrupt = str(viz.get("vtkhdf_sidecar_on_interrupt", "partial"))
    if on_interrupt not in ("partial", "skip"):
        raise ValueError(
            "io.viz.vtkhdf_sidecar_on_interrupt must be 'partial' or 'skip'; "
            f"got {on_interrupt!r}"
        )

    return VtkHdfSidecarConfig(
        fields=fields,
        sim=int(viz.get("sim", 0)),
        channel=int(viz.get("channel", 0)),
        association=association,  # type: ignore[arg-type]
        time_stride=time_stride,
        on_interrupt=on_interrupt,  # type: ignore[arg-type]
    )


def _rollout_is_interrupted(handle: h5py.File) -> bool:
    if ROLLOUT_STATUS_ATTR not in handle.attrs:
        return False
    return attr_as_str(handle.attrs[ROLLOUT_STATUS_ATTR]) == "interrupted"


def _read_time_values(handle: h5py.File, n_alloc: int) -> np.ndarray:
    """``time/time`` over every allocated slot (unwritten slots hold the fill value)."""
    path = time_disk_path("time")
    if path not in handle:
        return np.arange(n_alloc, dtype=np.float64)
    times = np.asarray(handle[path]).reshape(-1).astype(np.float64)[:n_alloc]
    if times.size < n_alloc:
        times = np.concatenate(
            [times, np.arange(times.size, n_alloc, dtype=np.float64)]
        )
    return times


def _origin_spacing(
    discretization: DiscretizationConfig,
    spatial_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    grid = discretization.spatial.grid or [1]
    resolution = discretization.spatial.resolution
    spacing = [1.0 if resolution is None else resolution for _ in grid]
    origin = [0.0 for _ in grid]
    unused = 3 - spatial_dim
    return (
        np.asarray([*origin[:spatial_dim][::-1], *[0.0] * unused], dtype=np.float64),
        np.asarray([*spacing[:spatial_dim][::-1], *[1.0] * unused], dtype=np.float64),
    )


def _index_to_physical_direction(spatial_dim: int) -> np.ndarray:
    """The row-major VTK ``Direction`` matrix, flattened."""
    # Column ``i`` is the physical axis along which the VTK index ``i`` runs. That is
    # the reverse of the spatial axes of the array.
    order = [*reversed(range(spatial_dim)), *range(spatial_dim, 3)]
    direction = np.zeros((3, 3), dtype=np.float64)
    for index_axis, physical_axis in enumerate(order):
        direction[physical_axis, index_axis] = 1.0
    return direction.reshape(-1)


def _whole_extent(cell_shape: tuple[int, ...]) -> np.ndarray:
    """VTK point extents ``(i, j, k)`` for cell arrays whose last axis is ``i``."""
    # The ImageData spec fixes ``WholeExtent`` at six entries, and ``Origin`` and
    # ``Spacing`` at three, whatever the dimension. An axis that a rollout does not have
    # is one cell thick.
    bounds = [bound for n in reversed(cell_shape) for bound in (0, n)]
    return np.array([*bounds, *[0] * (6 - len(bounds))], dtype=np.int64)


def _write_steps_group(
    vtkhdf: h5py.Group,
    *,
    time_values: np.ndarray,
    time_indices: tuple[int, ...],
    array_names: tuple[str, ...],
) -> None:
    n_steps = len(time_indices)
    steps = vtkhdf.create_group("Steps")
    steps.attrs["NSteps"] = np.int64(n_steps)
    steps.create_dataset(
        "Values",
        data=time_values[list(time_indices)].astype(np.float64),
    )
    # Temporal ImageData arrays are (T, *spatial); vtkHDFReader indexes the time axis.
    offsets = np.arange(n_steps, dtype=np.int64)
    cell_offsets = steps.create_group("CellDataOffsets")
    for name in array_names:
        cell_offsets.create_dataset(name, data=offsets)


def _regular_time_stride(
    time_indices: tuple[int, ...],
) -> tuple[int, int, int] | None:
    """Return ``(start, stride, count)`` when indices are evenly spaced."""
    if not time_indices:
        return None
    if len(time_indices) == 1:
        return (time_indices[0], 1, 1)
    stride = time_indices[1] - time_indices[0]
    if stride <= 0:
        return None
    for i in range(2, len(time_indices)):
        if time_indices[i] - time_indices[i - 1] != stride:
            return None
    return (time_indices[0], stride, len(time_indices))


def _observable_cell_shape(full_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Spatial extents ``*spatial`` from grouped ``(B, C, T, *spatial)`` observables."""
    dims = RolloutAxes.from_field_shape(full_shape)
    return tuple(full_shape[i] for i in dims.X)


def _hyperslab_selection(
    rank: int,
    axis_slices: dict[int, slice],
) -> tuple[slice, ...]:
    """Build a rank-preserving hyperslab covering ``axis_slices``."""
    selection = [slice(None)] * rank
    for axis, slab in axis_slices.items():
        selection[axis] = slab
    return tuple(selection)


def _contiguous_time_vds_supported(
    dataset: h5py.Dataset,
    *,
    time_start: int,
    time_stop: int,
) -> bool:
    """Whether one VDS hyperslab can span the source time selection."""
    # The rollout observables have shape ``(B, C, T, *spatial)`` with time on
    # `RolloutAxes.T`. The HDF5 writer gives them a unit time chunk. HDF5 rejects one
    # virtual mapping that crosses many unit-length time chunks. The function probes the
    # chunk geometry and does not catch the mapping error at run time.
    chunks = dataset.chunks
    if chunks is None:
        return True
    try:
        dims = RolloutAxes.from_field_shape(dataset.shape)
    except ValueError:
        return False
    if len(chunks) <= dims.T:
        return False
    time_chunk = int(chunks[dims.T])
    if time_chunk <= 0:
        return False
    span = time_stop - time_start
    return time_chunk >= span


def _write_virtual_temporal_array(
    handle: h5py.File,
    *,
    dest_path: str,
    source_path: str,
    dtype: np.dtype,
    sim: int,
    channel: int,
    time_indices: tuple[int, ...],
    cell_shape: tuple[int, ...],
) -> None:
    """Map a grouped observable into a VTK ``(T, *spatial)`` virtual dataset."""
    source = handle[source_path]
    source_shape = tuple(int(dim) for dim in source.shape)
    expected_cell_shape = _observable_cell_shape(source_shape)
    if tuple(cell_shape) != expected_cell_shape:
        raise ValueError(
            f"VTKHDF cell shape mismatch for {source_path}: "
            f"expected {expected_cell_shape} from dataset shape {source_shape}, "
            f"got {cell_shape}"
        )

    layout_shape = (len(time_indices), *cell_shape)
    dest_rank = len(layout_shape)
    source_rank = len(source_shape)
    vsource = h5py.VirtualSource(
        handle.filename,
        source_path,
        shape=source_shape,
        dtype=source.dtype,
    )

    layout = h5py.VirtualLayout(layout_shape, dtype=dtype)
    axes = RolloutAxes.from_field_shape(source_shape)
    regular = _regular_time_stride(time_indices)
    time_slice: slice | None = None
    if regular is not None:
        start, stride, count = regular
        stop = start + count * stride
        if _contiguous_time_vds_supported(source, time_start=start, time_stop=stop):
            time_slice = slice(start, stop, stride)

    try:
        if time_slice is not None:
            layout[
                _hyperslab_selection(dest_rank, {0: slice(0, len(time_indices))})
            ] = vsource[
                _hyperslab_selection(
                    source_rank,
                    {
                        axes.B: slice(sim, sim + 1),
                        axes.C: slice(channel, channel + 1),
                        axes.T: time_slice,
                    },
                )
            ]
        else:
            for out_idx, t_idx in enumerate(time_indices):
                layout[
                    _hyperslab_selection(dest_rank, {0: slice(out_idx, out_idx + 1)})
                ] = vsource[
                    _hyperslab_selection(
                        source_rank,
                        {
                            axes.B: slice(sim, sim + 1),
                            axes.C: slice(channel, channel + 1),
                            axes.T: slice(t_idx, t_idx + 1),
                        },
                    )
                ]
    except ValueError as exc:
        raise ValueError(
            f"VTKHDF VDS mapping failed for {dest_path}: "
            f"source_shape={source_shape}, layout_shape={layout_shape}, "
            f"sim={sim}, channel={channel}, time_indices_len={len(time_indices)}"
        ) from exc

    handle.create_virtual_dataset(dest_path, layout, fillvalue=np.nan)


def _verify_vtkhdf_tree(
    handle: h5py.File,
    *,
    data_group_name: str,
    array_names: tuple[str, ...],
    n_steps: int,
) -> None:
    """Raise if the VTKHDF tree is incomplete after a sidecar write."""
    if "VTKHDF" not in handle:
        raise RuntimeError("VTKHDF group missing after sidecar write")
    if "Steps" not in handle["VTKHDF"]:
        raise RuntimeError("VTKHDF/Steps missing after sidecar write")
    steps = handle["VTKHDF/Steps"]
    if int(steps.attrs["NSteps"]) != n_steps:
        raise RuntimeError(
            f"VTKHDF/Steps/NSteps={steps.attrs['NSteps']!r}, expected {n_steps}"
        )
    data_group = handle[f"VTKHDF/{data_group_name}"]
    for name in array_names:
        path = f"{data_group_name}/{name}"
        if path not in handle["VTKHDF"]:
            raise RuntimeError(f"VTKHDF/{path} missing after sidecar write")
        if tuple(data_group[name].shape[:1]) != (n_steps,):
            raise RuntimeError(
                f"VTKHDF/{path} time axis {data_group[name].shape}, "
                f"expected ({n_steps}, ...)"
            )


class RolloutVtkHdfSidecarWriter:
    """A writer of the zero-copy ``/VTKHDF`` view tree of a grouped rollout file."""

    def write_for_rollout(
        self,
        h5_path: Path,
        *,
        config: VtkHdfSidecarConfig,
    ) -> Path | None:
        """
        Write the ``/VTKHDF`` tree into a rollout file and link ``rollout.vtkhdf``.

        The tree replaces any earlier ``VTKHDF`` group. The function checks the finished
        tree and raises a ``RuntimeError`` if it is incomplete.

        Args:
            h5_path: The grouped rollout file.
            config: The sidecar options.

        Returns:
            *h5_path*, or `None` when the rollout was interrupted and
            ``config.on_interrupt`` is ``skip``.

        Raises:
            FileNotFoundError: If *h5_path* is not a file.
            ValueError: If the file has no ``discretization`` attribute, the
                discretization has no ``spatial.grid`` or the file holds none of the
                requested observables.
        """
        if not h5_path.is_file():
            raise FileNotFoundError(h5_path)

        with h5py.File(h5_path, "r") as handle:
            if DISCRETIZATION_ATTR not in handle.attrs:
                raise ValueError(f"HDF5 file missing discretization attrs: {h5_path}")
            discretization = load_discretization_from_attrs(handle)
            grid = discretization.spatial.grid
            if grid is None:
                raise ValueError(
                    f"HDF5 discretization missing spatial.grid for VTKHDF: {h5_path}"
                )
            spatial_shape = tuple(grid)
            spatial_dim = len(spatial_shape)
            n_alloc = allocated_time_slots(handle)
            slots = recorded_time_slots(handle, sim=config.sim)
            time_values = _read_time_values(handle, n_alloc)
            interrupted = _rollout_is_interrupted(handle)

            # Default: every recorded macroscopic field (physics-agnostic).
            requested = config.fields or tuple(list_observable_keys(handle))
            field_names = [
                name
                for name in requested
                if grouped_disk_path("observables", name) in handle
            ]
            if not field_names:
                raise ValueError(
                    f"No requested observables found in {h5_path}; "
                    f"requested={requested}"
                )

            field_meta: dict[str, dict[str, Any]] = {}
            for name in field_names:
                path = grouped_disk_path("observables", name)
                dataset = handle[path]
                field_meta[name] = {
                    "path": path,
                    "full_shape": tuple(int(dim) for dim in dataset.shape),
                    "n_channels": int(dataset.shape[1]),
                    "dtype": dataset.dtype,
                }

        if interrupted and config.on_interrupt == "skip":
            return None

        time_indices = tuple(int(slot) for slot in slots[:: config.time_stride])
        exports: list[tuple[str, dict[str, Any], int]] = []
        for name, meta in field_meta.items():
            for attr_name, channel in _vtkhdf_field_exports(name, meta):
                channel_idx = config.channel if channel is None else channel
                exports.append((attr_name, meta, channel_idx))

        origin, spacing = _origin_spacing(discretization, spatial_dim)
        array_names = tuple(name for name, _, _ in exports)

        with h5py.File(h5_path, "a") as handle:
            if "VTKHDF" in handle:
                del handle["VTKHDF"]
            vtkhdf = handle.create_group("VTKHDF")
            vtkhdf.attrs["Version"] = _VTKHDF_VERSION
            _set_ascii_attr(vtkhdf, "Type", "ImageData")
            vtkhdf.attrs["WholeExtent"] = _whole_extent(spatial_shape)
            vtkhdf.attrs["Origin"] = origin
            vtkhdf.attrs["Spacing"] = spacing
            vtkhdf.attrs["Direction"] = _index_to_physical_direction(spatial_dim)

            data_group_name = (
                "PointData" if config.association == "Node" else "CellData"
            )
            data_group = vtkhdf.create_group(data_group_name)
            for name, meta in field_meta.items():
                if int(meta["n_channels"]) == 1 and name in array_names:
                    _set_ascii_attr(data_group, "Scalars", name)
                    break

            # Write temporal metadata before the (potentially slow) VDS pass so
            # chunked long rollouts still expose NSteps if field mapping fails.
            _write_steps_group(
                vtkhdf,
                time_values=time_values,
                time_indices=time_indices,
                array_names=array_names,
            )

            for attr_name, meta, channel_idx in exports:
                dest_path = f"VTKHDF/{data_group_name}/{attr_name}"
                field_cell_shape = _observable_cell_shape(meta["full_shape"])
                _write_virtual_temporal_array(
                    handle,
                    dest_path=dest_path,
                    source_path=meta["path"],
                    dtype=np.dtype(meta["dtype"]),
                    sim=config.sim,
                    channel=channel_idx,
                    time_indices=time_indices,
                    cell_shape=field_cell_shape,
                )
            handle.flush()
            _verify_vtkhdf_tree(
                handle,
                data_group_name=data_group_name,
                array_names=array_names,
                n_steps=len(time_indices),
            )

        ensure_rollout_vtkhdf_hardlink(h5_path)
        return h5_path
