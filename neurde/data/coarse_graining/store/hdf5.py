# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the coarsened rollout as an HDF5 file.

``run_hdf5_backend`` writes the file in one of two ways. On one rank it coarsens each
dataset with Dask and writes one contiguous file. On several MPI ranks each rank writes
a shard, and rank 0 joins the shards in a virtual dataset. The module also holds the
writers for the time arrays, the constant images, the porosity and the initial
conditions.

It is separate from ``adios2.py`` because the file formats differ. It holds the writers
that ``adios2.py`` reuses.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import dask.array as da
import h5py
import numpy as np

from neurde.data.coarse_graining.classify import (
    DatasetMetaData,
    DatasetPlan,
    is_dataset_like,
)
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.metadata import update_output_discretization_attr
from neurde.data.coarse_graining.ops.apply import coarsen_window
from neurde.data.coarse_graining.ops.box import (
    box_coarsen,
    coarse_time_windows,
    reduce_time_array,
    spatial_block_factors,
    window_frame,
)
from neurde.data.coarse_graining.ops.masks import coarse_history_entries, coarsen_mask
from neurde.data.coarse_graining.ops.porous import (
    POROSITY_DATASET,
    fluid_average,
    on_rollout_axes,
    record_chunks,
)
from neurde.data.coarse_graining.ops.spectral import (
    coarse_index_range,
    fft_real_space_slices,
    spectral_cutoff_coarsen,
    spectral_cutoff_mpi,
)
from neurde.data.coarse_graining.ops.vorticity import (
    VELOCITY_DATASET,
    VORTICITY_DATASET,
    select_vorticity_method,
)
from neurde.data.coarse_graining.schedule import (
    contiguous_array_chunks,
    dask_scheduler,
    local_spatial_slices,
    mpi_comm,
    spatial_slicer,
)
from neurde.data.coarse_graining.store.hdf5_slab_async import Hdf5SlabWriteQueue
from neurde.data.coarse_graining.store.hdf5_vorticity import (
    assert_time_axis_reduced,
    assert_vorticity_recomputed,
    recompute_vorticity_in_output,
)
from neurde.data.coarse_graining.timing import log_timing
from neurde.fields import RolloutAxes
from neurde.io.rollout.attrs import (
    TIME_STRIDE_ATTR,
)
from neurde.io.rollout.backends.hdf5.plugin_compat import (
    configure_blosc2_threads,
    register_hdf5plugin_filters,
)
from neurde.io.rollout.contract import GEOMETRY_DISK_GROUP, IC_ROOT
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.domain import infer_mesh_shape

if TYPE_CHECKING:
    from neurde.io.rollout.read.paths import RolloutHandle

logger = NeurdeProcessLog(__name__)


class DatasetSink(Protocol):
    """
    A destination of the 1-D and constant datasets.

    The destination is an open HDF5 file or an in-memory sink.
    """

    def create_dataset(
        self, name: str, *, data: np.ndarray, **kwargs: object
    ) -> object:
        """
        Create a dataset that holds ``data``.

        Args:
            name: Path of the dataset.
            data: The values of the dataset.
            **kwargs: Creation options. An HDF5 file reads them. An in-memory sink
                ignores them.

        Returns:
            The new dataset.
        """
        ...


def run_hdf5_backend(config: CoarseGrainConfig, plan: DatasetPlan) -> Path:
    """
    Write the coarsened rollout of the plan as an HDF5 file.

    With the ``mpi`` scheduler and more than one rank, each rank writes a shard of the
    spatial bricks. Otherwise one process writes the file. Rank 0 publishes the output
    in the manifest when the config uses the tier layout. A helper raises ``ValueError``
    when the product of ``mesh_shape`` differs from the number of ranks.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.

    Returns:
        The path of the output file.
    """
    if str(config.io.compression).strip().lower() == "blosc2":
        configure_blosc2_threads(config.io.blosc2_nthreads)
    register_hdf5plugin_filters()

    rank, world_size = 0, 1
    if config.scheduler == "mpi":
        _comm, rank, world_size = mpi_comm()

    target = config.output_file_path
    if rank == 0:
        config.effective_output_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            config.shards_dir.mkdir(parents=True, exist_ok=True)

    dims = config.rollout_axes
    spatial_sizes = [plan.ref_shape[axis] for axis in dims.X]
    factors = spatial_block_factors(spatial_sizes, config.targets_spatial)

    with dask_scheduler(config.scheduler):
        if world_size > 1:
            _run_mpi_shards(config, plan, rank, world_size, factors)
        else:
            _run_contiguous(config, plan, factors)

    if (
        rank == 0
        and config.use_tier_layout
        and config.resolved_simulation_dir is not None
    ):
        from neurde.io.dataset.layout import tier_key
        from neurde.io.dataset.manifest import publish_slot

        publish_slot(config.resolved_simulation_dir, tier_key(config.targets_spatial))
        logger.info("Published tier dataset: %s", target)
    if rank == 0:
        logger.info("Coarse-graining complete.")
    return target


def _run_contiguous(
    config: CoarseGrainConfig, plan: DatasetPlan, factors: list[int]
) -> None:
    dims = config.rollout_axes
    target = config.output_file_path
    with (
        h5py.File(config.effective_input_file, "r") as fin,
        h5py.File(target, "w") as fout,
    ):
        for key, val in fin.attrs.items():
            fout.attrs[key] = val
        update_output_discretization_attr(
            fout,
            config.targets_spatial,
            plan.temporal_factor,
        )
        for name in plan.other_datasets:
            fin.copy(fin[name], fout, name=name)
            logger.info("Copied dataset %s unchanged.", name)
        write_geometry_masks(config, plan, fin, fout, factors)
        write_geometry_history(config, plan, fin, fout, factors)

        slab_q = _make_slab_queue(config)
        try:
            for name, meta in plan.datasets_spatial.items():
                with log_timing(logger, "coarsen", dataset=name):
                    _coarsen_dataset_contiguous(
                        config,
                        fin,
                        fout,
                        name,
                        meta.shape,
                        factors,
                        slab_q,
                        plan.unrecorded_slots,
                        fluid_fraction=plan.fluid_fraction,
                    )
            write_porosity(config, plan, fin, fout, factors)
            write_constant_images(config, fin, fout, plan)
            write_time_arrays(config, fin, fout, plan)
            write_initial_conditions(config, plan, fin, fout, factors)
        finally:
            if slab_q is not None:
                slab_q.finish()

        with log_timing(logger, "merge-recompute-vorticity"):
            recompute_vorticity_in_output(config, fin, fout)
            method = select_vorticity_method(config.vorticity, attrs=fin.attrs)
            if method is not None and plan.velocity_name is not None:
                assert_vorticity_recomputed(fout, plan.vorticity_name)
        assert_time_axis_reduced(
            fin, fout, plan.temporal_factor, dims, plan.velocity_name
        )
        _copy_dataset_attrs(fin, fout)
        fout.attrs[TIME_STRIDE_ATTR] = plan.temporal_factor


def _coarsen_dataset_contiguous(
    config: CoarseGrainConfig,
    fin: h5py.File,
    fout: h5py.File,
    name: str,
    shape_in: tuple[int, ...],
    factors: list[int],
    slab_q: Hdf5SlabWriteQueue | None,
    ignore_unrecorded: bool,
    *,
    fluid_fraction: DatasetMetaData | None = None,
) -> None:
    dims = config.rollout_axes
    chunks = contiguous_array_chunks(
        shape_in,
        dims,
        factors,
        _temporal_factor_from_config(config, shape_in, dims),
        config.chunks,
        itemsize=int(fin[name].dtype.itemsize),
    )
    source = da.from_array(fin[name], chunks=chunks, lock=True)
    if fluid_fraction is None:
        coarse = _coarsen_array(config, source, dims, factors, ignore_unrecorded)
    else:
        coarse = fluid_average(
            source,
            _fraction(fin, fluid_fraction.name, chunks, dims),
            dims,
            factors,
            _temporal_factor_from_config(config, shape_in, dims),
            superficial=name.rsplit("/", 1)[-1] in config.superficial,
            targets_spatial=config.targets_spatial,
            time_method=config.time_method,
            ignore_unrecorded=ignore_unrecorded,
        )
    out_chunks = _output_chunks(tuple(coarse.shape), dims, config.targets_spatial)
    dataset_out = fout.create_dataset(
        name,
        shape=tuple(coarse.shape),
        dtype=fin[name].dtype,
        chunks=out_chunks,
        **config.hdf5_dataset_compression_kwargs(),
    )
    if slab_q is None:
        da.store(coarse, dataset_out, lock=True)  # ty: ignore[invalid-argument-type]
        return
    _store_via_async(coarse, dataset_out, dims, slab_q)


def _fraction(
    fin: h5py.File,
    record: str,
    chunks: Sequence[int | tuple[int, ...]],
    dims: RolloutAxes,
) -> da.Array:
    """Read the fluid fraction ``record`` on the rollout axes, in the field chunks."""
    return on_rollout_axes(
        da.from_array(fin[record], chunks=record_chunks(chunks, dims), lock=True)
    )


def write_porosity(
    config: CoarseGrainConfig,
    plan: DatasetPlan,
    fin: h5py.File,
    fout: h5py.File,
    factors: Sequence[int],
) -> None:
    """
    Write the porosity of the time axis and of the initial state.

    The porosity is the mean of the fluid fraction over each coarse cell. The function
    writes nothing when the input has no fluid fraction.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.
        fin: The open input file.
        fout: The open output file.
        factors: Block size along each spatial axis.
    """
    if plan.fluid_fraction is None:
        return
    dims = config.rollout_axes
    shape = list(plan.ref_shape)
    shape[dims.C] = 1
    chunks = contiguous_array_chunks(
        tuple(shape),
        dims,
        factors,
        plan.temporal_factor,
        config.chunks,
        itemsize=int(fin[plan.fluid_fraction.name].dtype.itemsize),
    )
    options = {
        "targets_spatial": config.targets_spatial,
        "time_method": config.time_method,
        "ignore_unrecorded": plan.unrecorded_slots,
    }
    fraction = _fraction(fin, plan.fluid_fraction.name, chunks, dims)
    coarse = box_coarsen(fraction, dims, factors, plan.temporal_factor, **options)
    dataset_out = fout.create_dataset(
        POROSITY_DATASET,
        shape=tuple(coarse.shape),
        dtype=np.float64,
        chunks=_output_chunks(tuple(coarse.shape), dims, config.targets_spatial),
        **config.hdf5_dataset_compression_kwargs(),
    )
    da.store(coarse, dataset_out, lock=True)  # ty: ignore[invalid-argument-type]
    if plan.initial_fluid_fraction is not None:
        initial = on_rollout_axes(da.asarray(fin[plan.initial_fluid_fraction.name][()]))
        fout.create_dataset(
            f"{IC_ROOT}/{POROSITY_DATASET}",
            data=box_coarsen(
                initial,
                dims,
                factors,
                1,
                targets_spatial=config.targets_spatial,
                time_method="last",
            ).compute(),
            **config.hdf5_dataset_compression_kwargs(),
        )
    logger.info("Porosity %r: shape %s", POROSITY_DATASET, tuple(coarse.shape))


def _store_via_async(
    coarse: da.Array,
    dataset_out: h5py.Dataset,
    dims: RolloutAxes,
    slab_q: Hdf5SlabWriteQueue,
) -> None:
    t_axis = dims.T
    t0 = 0
    for size in coarse.chunks[t_axis]:
        t1 = t0 + int(size)
        slicer = [slice(None)] * coarse.ndim
        slicer[t_axis] = slice(t0, t1)
        block = np.asarray(coarse[tuple(slicer)].compute())
        slab_q.submit(dataset_out, tuple(slicer), block)
        t0 = t1


def _coarsen_array(
    config: CoarseGrainConfig,
    source: da.Array,
    dims: RolloutAxes,
    factors: list[int],
    ignore_unrecorded: bool,
) -> da.Array:
    tf = _temporal_factor_from_config(config, source.shape, dims)
    if config.filter == "spectral_cutoff":
        return spectral_cutoff_coarsen(
            source,
            dims,
            config.targets_spatial,
            tf,
            time_method=config.time_method,
            ignore_unrecorded=ignore_unrecorded,
        )
    return box_coarsen(
        source,
        dims,
        factors,
        tf,
        targets_spatial=config.targets_spatial,
        time_method=config.time_method,
        ignore_unrecorded=ignore_unrecorded,
    )


def _temporal_factor_from_config(
    config: CoarseGrainConfig, shape: tuple[int, ...], dims: RolloutAxes
) -> int:
    if config.temporal_factor == "auto":
        return max(1, round(shape[dims.X[-1]] / float(config.targets_spatial[-1])))
    return config.temporal_factor


def _output_chunks(
    out_shape: tuple[int, ...], dims: RolloutAxes, targets: Sequence[int]
) -> tuple[int, ...]:
    chunks = list(out_shape)
    chunks[dims.B] = 1
    chunks[dims.T] = 1
    for axis, target in zip(dims.X, targets, strict=False):
        chunks[axis] = target
    return tuple(chunks)


def write_time_arrays(
    config: CoarseGrainConfig,
    fin: RolloutHandle,
    fout: DatasetSink,
    plan: DatasetPlan,
) -> None:
    """
    Write the 1-D time datasets reduced along time.

    ``time_index`` becomes the ordinal of the coarse frame, starting at 1, when the
    temporal factor exceeds 1. Every other dataset follows ``time_method``.

    Args:
        config: The coarse-graining settings.
        fin: The open input file.
        fout: The destination of the datasets.
        plan: The dataset plan of the input file.
    """
    tf = plan.temporal_factor
    for name in plan.datasets_1d_time:
        data = np.asarray(fin[name][()])
        basename = name.rsplit("/", 1)[-1]
        if basename == "time_index" and tf > 1:
            reduced = np.arange(1, data.shape[0] // tf + 1, dtype=np.int64)
        else:
            reduced = reduce_time_array(data, tf, config.time_method)
        fout.create_dataset(name, data=reduced)
        logger.info("Time dataset %s: %s -> %s", name, data.shape, reduced.shape)


def write_initial_conditions(
    config: CoarseGrainConfig,
    plan: DatasetPlan,
    fin: h5py.File,
    fout: h5py.File,
    factors: Sequence[int],
) -> None:
    """
    Write the initial-condition fields on the coarse grid.

    ``initial_conditions/`` holds the state before the first step, on the fine grid. It
    belongs to the format and not to the time axis. The function filters each field like
    a frame of the time axis. It recomputes the vorticity from the filtered velocity, as
    for the time axis.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.
        fin: The open input file.
        fout: The open output file.
        factors: Block size along each spatial axis.
    """
    dims = config.rollout_axes
    for name in plan.datasets_initial:
        if plan.initial_fluid_fraction is None:
            coarse = coarsen_window(
                np.asarray(fin[name][()]),
                dims,
                filter_name=config.filter,
                spatial_factors=factors,
                targets_spatial=config.targets_spatial,
                time_method="last",
            )
        else:
            coarse = np.asarray(
                fluid_average(
                    da.asarray(fin[name][()]),
                    on_rollout_axes(
                        da.asarray(fin[plan.initial_fluid_fraction.name][()])
                    ),
                    dims,
                    factors,
                    1,
                    superficial=name.rsplit("/", 1)[-1] in config.superficial,
                    targets_spatial=config.targets_spatial,
                    time_method="last",
                ).compute()
            )
        fout.create_dataset(
            name, data=coarse, **config.hdf5_dataset_compression_kwargs()
        )
    velocity = f"{IC_ROOT}/{VELOCITY_DATASET}"
    if velocity in fout:
        recompute_vorticity_in_output(
            config,
            fin,
            fout,
            velocity_name=velocity,
            vorticity_name=f"{IC_ROOT}/{VORTICITY_DATASET}",
        )


def write_geometry_masks(
    config: CoarseGrainConfig,
    plan: DatasetPlan,
    fin: h5py.File,
    fout: h5py.File,
    factors: Sequence[int],
) -> None:
    """
    Write the geometry masks on the coarse grid, with the attributes of their groups.

    A mask of ``geometry/`` describes the cells of the fields beside it, so it follows
    them to the coarse grid. The function coarsens each by its block extremum
    (:func:`~neurde.data.coarse_graining.ops.masks.coarsen_mask`). It copies the
    attributes of the groups that hold them, which an overlay needs for its style.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.
        fin: The open input file.
        fout: The open output file.
        factors: Block size along each spatial axis.
    """
    for name in plan.geometry_masks:
        coarse = coarsen_mask(
            name, np.asarray(fin[name][()]), factors, config.targets_spatial
        )
        fout.create_dataset(
            name, data=coarse, **config.hdf5_dataset_compression_kwargs()
        )
        group = name.rsplit("/", 1)[0]
        while group:
            for key, value in fin[group].attrs.items():
                fout[group].attrs[key] = value
            group = group.rpartition("/")[0]
        logger.info("Coarsened geometry mask %s to %s.", name, coarse.shape)


def write_geometry_history(
    config: CoarseGrainConfig,
    plan: DatasetPlan,
    fin: h5py.File,
    fout: h5py.File,
    factors: Sequence[int],
) -> None:
    """
    Write the history of a moving geometry on the coarse grid and the coarse time axis.

    The masks of each entry are coarsened as the masks of ``geometry/masks``. The slots
    move to the coarse time axis (:func:`~neurde.data.coarse_graining.ops.masks.coarse_history_entries`),
    and the file keeps the last entry of the changes that land on one coarse frame.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.
        fin: The open input file.
        fout: The open output file.
        factors: Block size along each spatial axis.
    """
    if not plan.geometry_history:
        return
    slot_path = f"{GEOMETRY_DISK_GROUP}/history/slot"
    keep, slots = coarse_history_entries(
        np.asarray(fin[slot_path][()]),
        temporal_factor=plan.temporal_factor,
        time_method=config.time_method,
        n_frames=len(coarse_time_windows(plan.time_steps, plan.temporal_factor)),
    )
    for name in plan.geometry_history:
        if name == slot_path:
            fout.create_dataset(name, data=slots)
            continue
        coarse = np.empty((0, *config.targets_spatial), dtype=np.uint8)
        if keep.size:
            coarse = np.stack(
                [
                    coarsen_mask(
                        name,
                        np.asarray(fin[name][int(entry)]),
                        factors,
                        config.targets_spatial,
                    )
                    for entry in keep
                ]
            )
        fout.create_dataset(
            name, data=coarse, **config.hdf5_dataset_compression_kwargs()
        )
    logger.info("Geometry history: %d changes -> %d", len(fin[slot_path]), len(keep))


def write_constant_images(
    config: CoarseGrainConfig,
    fin: RolloutHandle,
    fout: DatasetSink,
    plan: DatasetPlan,
) -> None:
    """
    Write the constant-image datasets reduced along time.

    Args:
        config: The coarse-graining settings.
        fin: The open input file.
        fout: The destination of the datasets.
        plan: The dataset plan of the input file.
    """
    dims = config.rollout_axes
    tf = plan.temporal_factor
    for name, meta in plan.datasets_constant.items():
        data = np.asarray(fin[name][()])
        t_axis = dims.T
        reduced = reduce_time_array(
            np.moveaxis(data, t_axis, 0),
            tf,
            config.time_method,
        )
        data_out = np.moveaxis(reduced, 0, t_axis)
        fout.create_dataset(
            name, data=data_out, **config.hdf5_dataset_compression_kwargs()
        )
        logger.info(
            "Constant-image %r: T=%d -> T_out=%d",
            name,
            meta.shape[t_axis],
            data_out.shape[t_axis],
        )


def _copy_dataset_attrs(fin: h5py.File, fout: h5py.File) -> None:
    def _copy(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if not is_dataset_like(obj):
            return
        if name not in fin or not is_dataset_like(fin[name]):
            return
        for attr_name, attr_val in fin[name].attrs.items():
            if attr_name not in obj.attrs:
                obj.attrs[attr_name] = attr_val

    fout.visititems(_copy)


def _make_slab_queue(config: CoarseGrainConfig) -> Hdf5SlabWriteQueue | None:
    if not config.io.async_writer or config.io.parallel_hdf5:
        return None
    mem_on = (
        config.io.async_queue_memory_fraction is not None
        and config.io.async_queue_memory_fraction > 0.0
    )
    if config.io.async_queue_memory_cap is not None:
        cap = max(2, config.io.async_queue_memory_cap)
    elif mem_on and config.io.async_queue_depth >= 2:
        cap = max(2, config.io.async_queue_depth)
    else:
        cap = None
    return Hdf5SlabWriteQueue(
        logger=logger,
        queue_depth=config.io.async_queue_depth,
        queue_memory_fraction=config.io.async_queue_memory_fraction,
        queue_memory_basis=config.io.async_queue_memory_basis,
        queue_memory_depth_cap=cap,
    )


def _global_out_shape(
    meta_shape: tuple[int, ...],
    dims: RolloutAxes,
    n_time_out: int,
    targets: Sequence[int],
) -> tuple[int, ...]:
    out = list(meta_shape)
    out[dims.T] = n_time_out
    for axis, target in zip(dims.X, targets, strict=True):
        out[axis] = target
    return tuple(out)


def _annotate_spatial_shard(
    ds: h5py.Dataset,
    name: str,
    spatial_start: Sequence[int],
    spatial_stop: Sequence[int],
    orig_shape: tuple[int, ...],
    dims: RolloutAxes,
) -> None:
    ds.attrs["dataset_name"] = name
    ds.attrs["spatial_start"] = list(spatial_start)
    ds.attrs["spatial_stop"] = list(spatial_stop)
    ds.attrs["orig_shape"] = orig_shape
    ds.attrs["axis_X"] = list(dims.X)


def _coarse_bounds_from_fine(
    fine_slices: Sequence[slice], factors: Sequence[int]
) -> tuple[list[int], list[int]]:
    starts: list[int] = []
    stops: list[int] = []
    for slc, factor in zip(fine_slices, factors, strict=True):
        lo, hi = coarse_index_range(slc, factor)
        starts.append(lo)
        stops.append(hi)
    return starts, stops


def _write_box_mpi_shard(
    config: CoarseGrainConfig,
    fin: h5py.File,
    fshard: h5py.File,
    name: str,
    meta: DatasetMetaData,
    dims: RolloutAxes,
    local_slices: Sequence[slice],
    factors: Sequence[int],
    windows: Sequence[slice],
) -> None:
    out_shape = list(meta.shape)
    out_shape[dims.T] = len(windows)
    for axis, factor, slc in zip(dims.X, factors, local_slices, strict=True):
        out_shape[axis] = (int(slc.stop) - int(slc.start)) // factor
    local_targets = [
        (int(slc.stop) - int(slc.start)) // factor
        for slc, factor in zip(local_slices, factors, strict=True)
    ]
    ds = fshard.create_dataset(
        name,
        shape=tuple(out_shape),
        dtype=fin[name].dtype,
        **config.hdf5_dataset_compression_kwargs(),
    )
    for t_out, window in enumerate(windows):
        slicer = list(spatial_slicer(meta.ndim, dims, local_slices))
        slicer[dims.T] = window
        local = np.asarray(fin[name][tuple(slicer)])
        coarse = coarsen_window(
            local,
            dims,
            filter_name="box",
            spatial_factors=factors,
            targets_spatial=local_targets,
            time_method=config.time_method,
        )
        out_slicer = [slice(None)] * len(out_shape)
        out_slicer[dims.T] = slice(t_out, t_out + 1)
        ds[tuple(out_slicer)] = coarse
    start, stop = _coarse_bounds_from_fine(local_slices, factors)
    _annotate_spatial_shard(
        ds,
        name,
        start,
        stop,
        _global_out_shape(meta.shape, dims, len(windows), config.targets_spatial),
        dims,
    )


def _write_spectral_mpi_shard(
    config: CoarseGrainConfig,
    fin: h5py.File,
    fshard: h5py.File,
    name: str,
    meta: DatasetMetaData,
    dims: RolloutAxes,
    spatial_sizes: Sequence[int],
    factors: Sequence[int],
    windows: Sequence[slice],
) -> None:
    fft_slices = fft_real_space_slices(spatial_sizes)
    start, stop = _coarse_bounds_from_fine(fft_slices, factors)
    out_shape = list(meta.shape)
    out_shape[dims.T] = len(windows)
    for axis, lo, hi in zip(dims.X, start, stop, strict=True):
        out_shape[axis] = hi - lo
    ds = fshard.create_dataset(
        name,
        shape=tuple(out_shape),
        dtype=fin[name].dtype,
        **config.hdf5_dataset_compression_kwargs(),
    )
    for t_out, window in enumerate(windows):
        slicer = list(spatial_slicer(meta.ndim, dims, fft_slices))
        slicer[dims.T] = window
        local = np.asarray(fin[name][tuple(slicer)])
        frames = []
        n_window = int(local.shape[dims.T])
        if config.time_method == "mean":
            window_frames = range(n_window)
        else:
            window_frames = [window_frame(n_window, config.time_method)]
        for t in window_frames:
            frame_slicer = [slice(None)] * local.ndim
            frame_slicer[dims.T] = slice(t, t + 1)
            frames.append(
                spectral_cutoff_mpi(
                    local[tuple(frame_slicer)],
                    dims,
                    config.targets_spatial,
                    spatial_sizes,
                )
            )
        coarse = (
            frames[0] if len(frames) == 1 else np.mean(np.stack(frames, axis=0), axis=0)
        )
        out_slicer = [slice(None)] * len(out_shape)
        out_slicer[dims.T] = slice(t_out, t_out + 1)
        ds[tuple(out_slicer)] = coarse
    _annotate_spatial_shard(
        ds,
        name,
        start,
        stop,
        _global_out_shape(meta.shape, dims, len(windows), config.targets_spatial),
        dims,
    )


def _run_mpi_shards(
    config: CoarseGrainConfig,
    plan: DatasetPlan,
    rank: int,
    world_size: int,
    factors: list[int],
) -> None:
    comm, _, _ = mpi_comm()
    dims = config.rollout_axes
    spatial_sizes = [plan.ref_shape[axis] for axis in dims.X]
    mesh = config.mesh_shape or infer_mesh_shape(spatial_sizes, world_size)
    if int(np.prod(mesh)) != world_size:
        raise ValueError(
            f"mesh_shape {mesh} product must equal world_size {world_size}"
        )
    local_slices = local_spatial_slices(spatial_sizes, mesh, rank, factors)
    shard_path = config.shards_dir / f"shard_{rank:03d}.h5"
    if rank == 0:
        config.shards_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    windows = coarse_time_windows(
        plan.time_steps,
        plan.temporal_factor,
    )

    with (
        h5py.File(config.effective_input_file, "r") as fin,
        h5py.File(shard_path, "w") as fshard,
    ):
        for name, meta in plan.datasets_spatial.items():
            if config.filter == "spectral_cutoff":
                _write_spectral_mpi_shard(
                    config,
                    fin,
                    fshard,
                    name,
                    meta,
                    dims,
                    spatial_sizes,
                    factors,
                    windows,
                )
            else:
                _write_box_mpi_shard(
                    config,
                    fin,
                    fshard,
                    name,
                    meta,
                    dims,
                    local_slices,
                    factors,
                    windows,
                )

    comm.Barrier()
    if rank != 0:
        return
    with (
        h5py.File(config.effective_input_file, "r") as fin,
        h5py.File(config.output_file_path, "w") as fout,
    ):
        for key, val in fin.attrs.items():
            fout.attrs[key] = val
        update_output_discretization_attr(
            fout,
            config.targets_spatial,
            plan.temporal_factor,
        )
        for name in plan.other_datasets:
            fin.copy(fin[name], fout, name=name)
        write_geometry_masks(config, plan, fin, fout, factors)
        write_geometry_history(config, plan, fin, fout, factors)
        _create_spatial_virtual_output(fout, config.shards_dir, dims)
        write_constant_images(config, fin, fout, plan)
        write_time_arrays(config, fin, fout, plan)
        write_initial_conditions(config, plan, fin, fout, factors)
        recompute_vorticity_in_output(config, fin, fout)
        method = select_vorticity_method(config.vorticity, attrs=fin.attrs)
        if method is not None and plan.velocity_name is not None:
            assert_vorticity_recomputed(fout, plan.vorticity_name)
        assert_time_axis_reduced(
            fin, fout, plan.temporal_factor, dims, plan.velocity_name
        )
        _copy_dataset_attrs(fin, fout)
        fout.attrs[TIME_STRIDE_ATTR] = plan.temporal_factor


def _create_spatial_virtual_output(
    fout: h5py.File, shards_dir: Path, dims: RolloutAxes
) -> None:
    grouped: dict[
        str,
        list[tuple[Path, str, dict[str, Any], np.dtype[np.generic], tuple[int, ...]]],
    ] = {}
    shard_files = sorted(shards_dir.glob("*.h5"))
    for shard_path in shard_files:
        with h5py.File(shard_path, "r") as fshard:

            def _collect(
                name: str,
                obj: h5py.Dataset | h5py.Group,
                shard_path: Path = shard_path,
            ) -> None:
                if not isinstance(obj, h5py.Dataset):
                    return
                dataset_name = obj.attrs.get("dataset_name", name)
                grouped.setdefault(str(dataset_name), []).append(
                    (shard_path, name, dict(obj.attrs), obj.dtype, obj.shape)
                )

            fshard.visititems(_collect)

    for dataset_name, slices in grouped.items():
        _, _, first_attrs, dtype, _ = slices[0]
        orig_shape = tuple(first_attrs["orig_shape"])
        axis_x = [int(v) for v in first_attrs["axis_X"]]
        layout = h5py.VirtualLayout(shape=orig_shape, dtype=dtype)
        for shard_path, slice_name, attrs, _, shard_shape in slices:
            start = [int(v) for v in attrs["spatial_start"]]
            stop = [int(v) for v in attrs["spatial_stop"]]
            target = [slice(None)] * len(orig_shape)
            for axis, lo, hi in zip(axis_x, start, stop, strict=True):
                target[axis] = slice(lo, hi)
            rel = shard_path.relative_to(Path(fout.filename).parent)
            layout[tuple(target)] = h5py.VirtualSource(
                str(rel), slice_name, shape=shard_shape
            )
        fout.create_virtual_dataset(dataset_name, layout)
        logger.info("Created spatial virtual dataset %s", dataset_name)


def setup_io_paths(config: CoarseGrainConfig) -> None:
    """
    Ask the user to confirm the settings when ``debug`` is set.

    An answer of no exits the process.

    Args:
        config: The coarse-graining settings.
    """
    if not config.debug:
        return
    while True:
        response = input("Proceed with these settings? [y/n]: ").strip().lower()
        if response in {"y", "yes"}:
            return
        if response in {"n", "no"}:
            logger.warning("Aborting.")
            sys.exit(0)
        print("Please enter 'y' or 'n'.")
