# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the coarsened rollout as an ADIOS2 BP stream.

``run_adios2_backend`` writes one step for each coarse time window. The initial
condition is the first step of the stream and holds no frame.

It is separate from ``hdf5.py`` because the BP format has its own writer and no MPI
path. The pipeline selects it with ``io.backend``. It reuses two writers of ``hdf5.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from neurde.data.coarse_graining.classify import DatasetPlan
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.ops.apply import coarsen_window
from neurde.data.coarse_graining.ops.box import (
    coarse_time_windows,
    spatial_block_factors,
)
from neurde.data.coarse_graining.ops.masks import coarsen_mask
from neurde.data.coarse_graining.ops.vorticity import (
    VELOCITY_DATASET,
    VORTICITY_DATASET,
    compute_vorticity_slab,
    restore_vorticity_layout,
    select_vorticity_method,
    velocity_components_to_front,
)
from neurde.data.coarse_graining.schedule import dask_scheduler
from neurde.data.coarse_graining.store.hdf5 import (
    write_constant_images,
    write_time_arrays,
)
from neurde.data.coarse_graining.timing import log_timing
from neurde.fields import RolloutAxes
from neurde.io.rollout.attrs import (
    TIME_STRIDE_ATTR,
)
from neurde.io.rollout.backends.adios2.writer import Adios2StepWriter
from neurde.io.rollout.contract import IC_ROOT
from neurde.io.rollout.read.bp import IC_PREFIX
from neurde.io.rollout.read.file import open_rollout_file
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import single_process_config

if TYPE_CHECKING:
    from neurde.io.rollout.read.file import ArrayIndex
    from neurde.io.rollout.read.paths import RolloutHandle

logger = NeurdeProcessLog(__name__)


def run_adios2_backend(config: CoarseGrainConfig, plan: DatasetPlan) -> Path:
    """
    Write the coarsened rollout of the plan as an ADIOS2 BP stream.

    The backend publishes the output in the manifest when the config uses the tier
    layout.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan of the input file.

    Returns:
        The path of the BP output.

    Raises:
        NotImplementedError: If the scheduler is ``mpi``. Use the hdf5 backend for
            spatial MPI shards.
    """
    if config.scheduler == "mpi":
        raise NotImplementedError(
            "ADIOS2 coarse-graining with scheduler='mpi' is not implemented; "
            "use io.backend='hdf5' for spatial MPI shards."
        )
    dims = config.rollout_axes
    spatial_sizes = [plan.ref_shape[axis] for axis in dims.X]
    factors = spatial_block_factors(spatial_sizes, config.targets_spatial)
    target = config.output_file_path
    target.parent.mkdir(parents=True, exist_ok=True)
    windows = coarse_time_windows(
        plan.time_steps,
        plan.temporal_factor,
    )

    with dask_scheduler(config.scheduler):
        with open_rollout_file(config.effective_input_file, backend="auto") as fin:
            static = _static_fields(config, fin, plan)
            initial_extras = {
                k: v for k, v in static.items() if k.startswith(IC_PREFIX)
            }
            extras = {k: v for k, v in static.items() if k not in initial_extras}
            method = select_vorticity_method(config.vorticity, attrs=fin.attrs)
            extra_attrs = {str(k): str(v) for k, v in fin.attrs.items()}
            extra_attrs[TIME_STRIDE_ATTR] = str(plan.temporal_factor)
            writer = Adios2StepWriter(
                output_path=str(target),
                process_config=single_process_config(device_type="cpu"),
                domain_decomposition=DomainDecomposition.disabled(),
                io_config=config.io,
                extra_attributes=extra_attrs,
            )
            try:
                # The initial condition is the stream's first step, which holds no frame.
                initial = _initial_payload(
                    config, fin, plan, dims, factors, initial_extras, method
                )
                if initial:
                    writer.write_step(initial)
                for t_out, window in enumerate(windows):
                    with log_timing(logger, "coarsen-step", t=t_out):
                        payload = _step_payload(
                            config,
                            fin,
                            plan,
                            dims,
                            factors,
                            window,
                            t_out,
                            extras,
                            method,
                        )
                    writer.write_step(payload)
            finally:
                writer.close()

    if config.use_tier_layout and config.resolved_simulation_dir is not None:
        from neurde.io.dataset.layout import tier_key
        from neurde.io.dataset.manifest import publish_slot

        publish_slot(
            config.resolved_simulation_dir,
            tier_key(config.targets_spatial),
            relative_path=target.relative_to(config.resolved_simulation_dir).as_posix(),
        )
    logger.info("Coarse-graining complete.")
    return target


def _initial_payload(
    config: CoarseGrainConfig,
    fin: RolloutHandle,
    plan: DatasetPlan,
    dims: RolloutAxes,
    factors: list[int],
    extras: dict[str, np.ndarray],
    method: str | None,
) -> dict[str, Any]:
    """
    Build the initial-condition step.

    The step filters each field like a frame of it, and recomputes the vorticity from
    the filtered velocity. A copied field (a scalar field, the clock) stays as it is. A
    BP step holds no time axis for a field, and a reader adds one.

    Args:
        config: The coarse-graining settings.
        fin: The open input file.
        plan: The dataset plan of the input file.
        dims: The rollout axes.
        factors: Block size along each spatial axis.
        extras: Fields that the step copies, by path.
        method: The vorticity method, or None to skip the recompute.

    Returns:
        The step payload, by dataset path.
    """
    payload: dict[str, Any] = {}
    for name in plan.datasets_initial:
        coarse = coarsen_window(
            np.asarray(fin[name][()]),
            dims,
            filter_name=config.filter,
            spatial_factors=factors,
            targets_spatial=config.targets_spatial,
            time_method="last",
        )
        payload[name] = np.take(coarse, 0, axis=dims.T)
    velocity = f"{IC_ROOT}/{VELOCITY_DATASET}"
    if method is not None and velocity in payload:
        payload[f"{IC_ROOT}/{VORTICITY_DATASET}"] = _vorticity_from_step(
            payload[velocity], dims, method, [1.0] * len(dims.X)
        )
    for name, arr in extras.items():
        payload[name] = np.take(arr, 0, axis=dims.T) if arr.ndim == dims.ndim else arr
    return payload


def _static_fields(
    config: CoarseGrainConfig, fin: RolloutHandle, plan: DatasetPlan
) -> dict[str, np.ndarray]:
    fields: dict[str, np.ndarray] = {}
    for name in plan.other_datasets:
        fields[name] = np.asarray(fin[name][...])
    spatial_sizes = [plan.ref_shape[axis] for axis in config.rollout_axes.X]
    factors = spatial_block_factors(spatial_sizes, config.targets_spatial)
    for name in plan.geometry_masks:
        fields[name] = coarsen_mask(
            name, np.asarray(fin[name][...]), factors, config.targets_spatial
        )
    time_holder = _AdiosArraySink()
    time_holder.attrs.update(dict(fin.attrs))
    write_constant_images(config, fin, time_holder, plan)
    write_time_arrays(config, fin, time_holder, plan)
    for name, dataset in time_holder.datasets.items():
        fields[name] = np.asarray(dataset.data)
    return fields


def _step_payload(
    config: CoarseGrainConfig,
    fin: RolloutHandle,
    plan: DatasetPlan,
    dims: RolloutAxes,
    factors: list[int],
    window: slice,
    t_out: int,
    extras: dict[str, np.ndarray],
    method: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for name, meta in plan.datasets_spatial.items():
        slicer = [slice(None)] * meta.ndim
        slicer[dims.T] = window
        local = np.asarray(fin[name][tuple(slicer)])
        coarse = coarsen_window(
            local,
            dims,
            filter_name=config.filter,
            spatial_factors=factors,
            targets_spatial=config.targets_spatial,
            time_method=config.time_method,
        )
        payload[name] = np.take(coarse, 0, axis=dims.T)

    velocity_name = VELOCITY_DATASET if VELOCITY_DATASET in payload else None
    if method is not None and velocity_name is not None:
        payload[plan.vorticity_name] = _vorticity_from_step(
            payload[velocity_name], dims, method, [1.0] * len(dims.X)
        )

    for name, arr in extras.items():
        if arr.ndim == 1:
            payload[name] = np.take(arr, min(t_out, arr.shape[0] - 1), axis=0)
        elif arr.ndim == dims.ndim:
            payload[name] = np.take(arr, min(t_out, arr.shape[dims.T] - 1), axis=dims.T)
        else:
            payload[name] = arr
    return payload


def _vorticity_from_step(
    velocity: np.ndarray, dims: RolloutAxes, method: str, spacing: list[float]
) -> np.ndarray:
    slab = np.asarray(velocity)
    if slab.ndim == dims.ndim - 1:
        # T already squeezed; restore a singleton T for the helper.
        expanded = np.expand_dims(slab, axis=dims.T)
    else:
        expanded = slab
    omega = compute_vorticity_slab(
        velocity_components_to_front(expanded, dims), method, spacing
    )
    out_shape = list(expanded.shape)
    out_shape[dims.C] = 1 if expanded.shape[dims.C] == 2 else 3
    restored = restore_vorticity_layout(omega, out_shape, dims)
    return np.take(restored, 0, axis=dims.T)


class _ArrayDataset:
    def __init__(self, data: np.ndarray, attrs: dict[str, Any] | None = None) -> None:
        self.data = np.asarray(data)
        self.attrs = dict(attrs or {})

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __getitem__(self, key: ArrayIndex) -> np.ndarray:
        return self.data[key]


class _AdiosArraySink:
    """Minimal h5py-like sink used to reuse 1D/constant writers."""

    def __init__(self) -> None:
        self.datasets: dict[str, _ArrayDataset] = {}
        self.attrs: dict[str, Any] = {}

    def create_dataset(
        self, name: str, *, data: np.ndarray, **kwargs: object
    ) -> _ArrayDataset:
        ds = _ArrayDataset(np.asarray(data))
        self.datasets[name] = ds
        return ds

    def __contains__(self, name: str) -> bool:
        return name in self.datasets

    def __getitem__(self, name: str) -> _ArrayDataset:
        return self.datasets[name]
