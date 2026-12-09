# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Recompute the vorticity in a coarsened HDF5 output and check the result.

``recompute_vorticity_in_output`` rewrites the vorticity from the coarse velocity.
``assert_vorticity_recomputed`` checks that the output holds the vorticity.
``assert_time_axis_reduced`` checks the reduced time axis.

It is separate from ``ops/vorticity.py`` because that file holds array maths, and this
one reads and writes h5py datasets slab by slab. Only ``hdf5.py`` calls it.
"""

from __future__ import annotations

import json

import h5py
import numpy as np

from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.ops.vorticity import (
    VELOCITY_DATASET,
    VORTICITY_DATASET,
    compute_vorticity_slab,
    restore_vorticity_layout,
    select_vorticity_method,
    velocity_components_to_front,
)
from neurde.data.coarse_graining.timing import TimingStats
from neurde.fields import RolloutAxes
from neurde.io.rollout.discretization_metadata import load_discretization_from_attrs
from neurde.logging import NeurdeProcessLog

logger = NeurdeProcessLog(__name__)


def _coarse_spacing(output_h5file: h5py.File, target_grid: list[int]) -> list[float]:
    fallback = [1.0] * len(target_grid)
    try:
        disc = load_discretization_from_attrs(output_h5file)
    except (KeyError, json.JSONDecodeError) as exc:
        logger.warning(
            "No usable discretization metadata (%s); using unit spacing.",
            exc,
        )
        return fallback

    if disc.spatial.length is not None and len(disc.spatial.length) == len(target_grid):
        return [
            length / float(target)
            for length, target in zip(disc.spatial.length, target_grid)
        ]
    if (
        disc.spatial.resolution is not None
        and disc.spatial.grid is not None
        and len(disc.spatial.grid) == len(target_grid)
    ):
        return [
            disc.spatial.resolution * (float(orig) / float(target))
            for orig, target in zip(disc.spatial.grid, target_grid)
        ]
    logger.warning("Incomplete discretization metadata; using unit spacing.")
    return fallback


def _dataset_paths(handle: h5py.File) -> set[str]:
    paths: list[str] = []

    def _visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if hasattr(obj, "shape") and hasattr(obj, "dtype"):
            paths.append(name)

    handle.visititems(_visit)
    return set(paths)


def recompute_vorticity_in_output(
    config: CoarseGrainConfig,
    input_h5file: h5py.File,
    output_h5file: h5py.File,
    *,
    velocity_name: str = VELOCITY_DATASET,
    vorticity_name: str = VORTICITY_DATASET,
) -> None:
    """
    Recompute the vorticity of the output from its coarse velocity.

    The function reads the velocity of each batch and time step, differentiates it, and
    writes the vorticity. It replaces an existing vorticity dataset and copies the
    attributes of the input dataset. The setting ``vorticity = none`` skips the
    recompute. A helper raises ``ValueError`` for ``auto`` when the input has no
    boundary conditions.

    Args:
        config: The coarse-graining settings.
        input_h5file: The open input file. Its attributes select the method.
        output_h5file: The open output file.
        velocity_name: Path of the velocity dataset in the output.
        vorticity_name: Path of the vorticity dataset to write.

    Raises:
        RuntimeError: If the output has no velocity dataset.
        ValueError: If the velocity has other than 2 or 3 components, or the number of
            components differs from the number of spatial axes.
    """
    method = select_vorticity_method(config.vorticity, attrs=input_h5file.attrs)
    if method is None:
        logger.info("vorticity='none'; skipping recompute.")
        return

    output_paths = _dataset_paths(output_h5file)
    if velocity_name not in output_paths:
        if config.vorticity in ("spectral", "finite_difference", "auto"):
            raise RuntimeError(
                "Vorticity recompute was requested but no velocity dataset "
                f"({velocity_name!r}) was found in the output."
            )
        logger.info("No velocity dataset; skipping vorticity recompute.")
        return

    dims = config.rollout_axes
    velocity_ds = output_h5file[velocity_name]
    shape = tuple(velocity_ds.shape)
    n_batches = shape[dims.B]
    n_components = shape[dims.C]
    n_time = shape[dims.T]
    spatial_grid = [shape[xi] for xi in dims.X]
    if n_components not in (2, 3):
        raise ValueError(
            f"Velocity has {n_components} components; vorticity requires 2 or 3."
        )
    if len(spatial_grid) != n_components:
        raise ValueError(
            f"Velocity has {n_components} components but {len(spatial_grid)} "
            "spatial axes."
        )

    spacing = _coarse_spacing(output_h5file, spatial_grid)
    out_components = 1 if n_components == 2 else 3
    out_shape = list(shape)
    out_shape[dims.C] = out_components

    if vorticity_name in output_h5file:
        del output_h5file[vorticity_name]

    chunks = list(out_shape)
    chunks[dims.B] = 1
    chunks[dims.T] = 1
    vort_ds = output_h5file.create_dataset(
        vorticity_name,
        shape=tuple(out_shape),
        dtype=np.float64,
        chunks=tuple(chunks),
        **config.hdf5_dataset_compression_kwargs(),
    )
    if vorticity_name in input_h5file:
        for key, val in input_h5file[vorticity_name].attrs.items():
            vort_ds.attrs[key] = val

    logger.info(
        "Recomputing vorticity from coarsened velocity using '%s' "
        "(spacing=%s, shape=%s).",
        method,
        spacing,
        tuple(out_shape),
    )
    timings = TimingStats()
    slabs = 0
    for b in range(n_batches):
        for t in range(n_time):
            in_slicer = [slice(None)] * len(shape)
            in_slicer[dims.B] = slice(b, b + 1)
            in_slicer[dims.T] = slice(t, t + 1)
            with timings.time("read"):
                slab = np.asarray(velocity_ds[tuple(in_slicer)])
            with timings.time("compute"):
                vel_cxyz = velocity_components_to_front(slab, dims)
                omega_cxyz = compute_vorticity_slab(vel_cxyz, method, spacing)
            with timings.time("write"):
                slab_out_shape = list(slab.shape)
                slab_out_shape[dims.C] = out_components
                restored = restore_vorticity_layout(omega_cxyz, slab_out_shape, dims)
                out_slicer = [slice(None)] * len(out_shape)
                out_slicer[dims.B] = slice(b, b + 1)
                out_slicer[dims.T] = slice(t, t + 1)
                vort_ds[tuple(out_slicer)] = np.ascontiguousarray(
                    restored, dtype=np.float64
                )
            slabs += 1
    logger.info(
        "Vorticity recompute complete: '%s' slabs=%d %s",
        vorticity_name,
        slabs,
        timings.as_log_fields(),
    )


def assert_vorticity_recomputed(output_h5file: h5py.File, name: str) -> None:
    """
    Assert that the output holds a non-empty vorticity dataset.

    Args:
        output_h5file: The open output file.
        name: Path of the vorticity dataset.

    Raises:
        RuntimeError: If the dataset is missing or empty.
    """
    if name not in _dataset_paths(output_h5file):
        raise RuntimeError(f"{name!r} missing from output after vorticity recompute.")
    if output_h5file[name].size == 0:
        raise RuntimeError(f"{name!r} present but empty after vorticity recompute.")


def assert_time_axis_reduced(
    input_h5file: h5py.File,
    output_h5file: h5py.File,
    temporal_factor: int,
    dims: RolloutAxes,
    velocity_name: str | None,
) -> None:
    """
    Assert that the coarse time axis has one frame for each window.

    A window holds ``temporal_factor`` fine steps. The check does nothing when
    ``velocity_name`` is None or either file lacks that dataset.

    Args:
        input_h5file: The open input file.
        output_h5file: The open output file.
        temporal_factor: Number of fine steps in each window.
        dims: The rollout axes.
        velocity_name: Path of the velocity dataset that gives the time length, or None.

    Raises:
        RuntimeError: If the output has other than ``fine // temporal_factor`` frames.
    """
    if velocity_name is None:
        return
    if velocity_name not in input_h5file or velocity_name not in output_h5file:
        return
    raw_t = int(input_h5file[velocity_name].shape[dims.T])
    out_t = int(output_h5file[velocity_name].shape[dims.T])
    expected = raw_t // temporal_factor
    if out_t != expected:
        raise RuntimeError(
            f"Output temporal grid mismatch: got {out_t}, expected {expected}."
        )
