# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarsen fields by a sharp Fourier cutoff.

The module cuts the spectrum of a field in Dask blocks of one process, or across MPI
ranks with mpi4py-fft. It also holds the index helpers that the MPI shards use.

It is separate from ``box.py`` because it needs FFT code and an optional dependency. The
import of mpi4py-fft stays lazy. ``apply.py`` and the hdf5 backend import it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import dask.array as da
import numpy as np

from neurde.config.task_models import TimeMethod
from neurde.data.coarse_graining.ops.box import box_coarsen
from neurde.fields import RolloutAxes


def _low_k_slices(n_out: int) -> tuple[slice, slice]:
    half = n_out // 2
    if n_out % 2 == 0:
        return slice(0, half), slice(-half, None)
    return slice(0, half + 1), slice(-half, None)


def kept_modes(k: np.ndarray, n_out: int) -> np.ndarray:
    """
    Mask the integer wavenumbers that a cutoff to ``n_out`` cells keeps.

    The cutoff keeps ``-n_out // 2`` to ``(n_out - 1) // 2``. For an even ``n_out`` it
    drops ``+n_out // 2``, which aliases onto the kept ``-n_out // 2``.

    Args:
        k: The integer wavenumbers of the fine grid.
        n_out: Number of cells of the coarse grid along the axis.

    Returns:
        A boolean array of the shape of ``k``, True where the mode survives.
    """
    half = n_out // 2
    return (k >= -half) & (k <= (n_out - 1) // 2)


def _copy_low_modes(source: np.ndarray, dest: np.ndarray, n_spatial: int) -> None:
    if n_spatial == 1:
        pos, neg = _low_k_slices(dest.shape[-1])
        dest[..., pos] = source[..., pos]
        dest[..., neg] = source[..., neg]
        return
    if n_spatial == 2:
        y_pos, y_neg = _low_k_slices(dest.shape[-2])
        x_pos, x_neg = _low_k_slices(dest.shape[-1])
        dest[..., y_pos, x_pos] = source[..., y_pos, x_pos]
        dest[..., y_pos, x_neg] = source[..., y_pos, x_neg]
        dest[..., y_neg, x_pos] = source[..., y_neg, x_pos]
        dest[..., y_neg, x_neg] = source[..., y_neg, x_neg]
        return
    if n_spatial == 3:
        z_pos, z_neg = _low_k_slices(dest.shape[-3])
        y_pos, y_neg = _low_k_slices(dest.shape[-2])
        x_pos, x_neg = _low_k_slices(dest.shape[-1])
        for z_d, z_s in ((z_pos, z_pos), (z_neg, z_neg)):
            dest[..., z_d, y_pos, x_pos] = source[..., z_s, y_pos, x_pos]
            dest[..., z_d, y_pos, x_neg] = source[..., z_s, y_pos, x_neg]
            dest[..., z_d, y_neg, x_pos] = source[..., z_s, y_neg, x_pos]
            dest[..., z_d, y_neg, x_neg] = source[..., z_s, y_neg, x_neg]
        return
    raise ValueError(f"spectral cutoff supports 1-3 spatial axes, got {n_spatial}")


def spectral_downsample_spatial(
    field: np.ndarray,
    spatial_axes: Sequence[int],
    targets: Sequence[int],
) -> np.ndarray:
    """
    Cut a field to ``targets`` cells along the spatial axes with a sharp Fourier cutoff.

    The cutoff keeps the lowest modes of each axis. The scale factor keeps the mean of
    the field. A call with more than three spatial axes raises ``ValueError``.

    Args:
        field: The array to cut.
        spatial_axes: The axes to cut, one to three.
        targets: Number of cells of the result along each of those axes.

    Returns:
        The real array, with ``targets`` cells along ``spatial_axes``.
    """
    array = np.asarray(field)
    n_spatial = len(spatial_axes)
    moved = np.moveaxis(array, list(spatial_axes), list(range(-n_spatial, 0)))
    in_spatial = moved.shape[-n_spatial:]
    fft_axes = tuple(range(-n_spatial, 0))
    hat = np.fft.fftn(moved, axes=fft_axes)
    out_shape = moved.shape[:-n_spatial] + tuple(targets)
    out_hat = np.zeros(out_shape, dtype=np.complex128)
    _copy_low_modes(hat, out_hat, n_spatial)
    scale = float(np.prod([t / n for t, n in zip(targets, in_spatial, strict=True)]))
    out = np.fft.ifftn(out_hat, axes=fft_axes).real * scale
    return np.moveaxis(out, list(range(-n_spatial, 0)), list(spatial_axes))


def spectral_cutoff_coarsen(
    arr: da.Array | np.ndarray,
    dims: RolloutAxes,
    targets_spatial: Sequence[int],
    temporal_factor: int,
    *,
    time_method: TimeMethod = "mean",
    ignore_unrecorded: bool = False,
) -> da.Array:
    """
    Cut the spatial spectrum, then reduce time by ``time_method``.

    The function rechunks each spatial axis into one chunk before the cutoff.

    Args:
        arr: The field, with the rollout axes.
        dims: The rollout axes.
        targets_spatial: Number of coarse cells along each spatial axis.
        temporal_factor: Number of fine steps in each window.
        time_method: Which frame a window gives: ``last``, ``center`` or ``mean``.
        ignore_unrecorded: With ``mean``, skip the frames that a thinned rollout left at
            NaN.

    Returns:
        The coarse field, as a Dask array.
    """
    data = da.asarray(arr)
    spatial_axes = tuple(dims.X)
    rechunk = {axis: -1 for axis in spatial_axes}
    data = data.rechunk(rechunk)

    def _cutoff(block: np.ndarray) -> np.ndarray:
        return spectral_downsample_spatial(block, spatial_axes, targets_spatial)

    out_chunks = list(data.chunks)
    for axis, target in zip(spatial_axes, targets_spatial, strict=True):
        out_chunks[axis] = (target,)

    spatial = data.map_blocks(
        _cutoff,
        dtype=data.dtype,
        chunks=tuple(out_chunks),
    )
    if temporal_factor <= 1:
        return spatial
    identity_factors = [1] * len(targets_spatial)
    return box_coarsen(
        spatial,
        dims,
        identity_factors,
        temporal_factor,
        targets_spatial=targets_spatial,
        time_method=time_method,
        ignore_unrecorded=ignore_unrecorded,
    )


# ``dist_arr`` is an mpi4py-fft ``DistArray``: an optional dependency without types,
# whose local-slice accessor differs across versions.
def _dist_local_slices(dist_arr: Any) -> tuple[slice, ...]:  # noqa: ANN401
    if hasattr(dist_arr, "local_slice"):
        slc = dist_arr.local_slice
        slc = slc() if callable(slc) else slc
        return tuple(slc)
    start = tuple(int(v) for v in dist_arr.substart)
    shape = tuple(int(v) for v in dist_arr.subshape)
    return tuple(slice(s, s + n) for s, n in zip(start, shape, strict=True))


def spectral_cutoff_mpi(
    local_field: np.ndarray,
    dims: RolloutAxes,
    targets_spatial: Sequence[int],
    global_spatial: Sequence[int],
) -> np.ndarray:
    """
    Cut the spectrum of a distributed field and subsample it.

    The function uses ``DistributedComplexFFT``. It zeroes the modes that
    ``spectral_downsample_spatial`` drops on the fine grid and transforms back. Both
    keep the wavenumbers ``-n_out // 2`` to ``(n_out - 1) // 2``. It then keeps every
    ``n // t``-th cell along each axis, aligned to the global grid. Here ``n`` and
    ``t`` are the numbers of fine and coarse cells. It needs mpi4py-fft and raises
    ``ImportError`` without it.

    Args:
        local_field: This rank's part of the field, with the rollout axes, in the
            real-space layout of mpi4py-fft.
        dims: The rollout axes.
        targets_spatial: Number of coarse cells along each spatial axis.
        global_spatial: Number of fine cells along each spatial axis.

    Returns:
        This rank's part of the coarse field.
    """
    from neurde.runtime.distributed.fft import (
        DistributedComplexFFT,
        local_fftfreq_grid,
        require_mpi4py_fft,
    )

    require_mpi4py_fft()
    spatial_ndim = len(global_spatial)
    moved = np.moveaxis(
        np.asarray(local_field),
        list(dims.X),
        list(range(-spatial_ndim, 0)),
    )
    head = moved.shape[:-spatial_ndim]
    fft = DistributedComplexFFT(tuple(global_spatial))
    factors = [n // t for n, t in zip(global_spatial, targets_spatial, strict=True)]
    local_out: list[np.ndarray] = []
    flat = moved.reshape((-1, *moved.shape[-spatial_ndim:]))
    for slab in flat:
        real = fft.new_real_space()
        np.asarray(real[...])[...] = np.asarray(slab, dtype=np.float64)
        hat = fft.forward(real)
        slc = _dist_local_slices(hat)
        k_list, _k_mag = local_fftfreq_grid(fft.global_shape, slc)
        local_hat = np.asarray(hat[...])
        mask = np.ones(local_hat.shape, dtype=bool)
        for k_mesh, n_out in zip(k_list, targets_spatial, strict=True):
            mask &= kept_modes(np.rint(k_mesh), n_out)
        hat[...] = np.where(mask, local_hat, 0)
        coarse_real = np.asarray(fft.backward(hat)).real
        real_slc = _dist_local_slices(real)
        local_out.append(_subsample_aligned(coarse_real, real_slc, factors))
    stacked = np.stack(local_out, axis=0).reshape(*head, *local_out[0].shape)
    return np.moveaxis(stacked, list(range(-spatial_ndim, 0)), list(dims.X))


def _subsample_aligned(
    local_real: np.ndarray,
    local_slices: Sequence[slice],
    factors: Sequence[int],
) -> np.ndarray:
    slicer: list[slice] = []
    for slc, factor in zip(local_slices, factors, strict=True):
        start = int(slc.start or 0)
        offset = (-start) % factor
        slicer.append(slice(offset, None, factor))
    return local_real[tuple(slicer)]


def fft_real_space_slices(global_spatial: Sequence[int]) -> list[slice]:
    """
    Return the real-space slices of this rank in the mpi4py-fft layout.

    Args:
        global_spatial: Number of fine cells along each spatial axis.

    Returns:
        One slice for each spatial axis, on the fine grid.
    """
    from neurde.runtime.distributed.fft import DistributedComplexFFT

    fft = DistributedComplexFFT(tuple(global_spatial))
    return list(_dist_local_slices(fft.new_real_space()))


def coarse_index_range(fine_slice: slice, factor: int) -> tuple[int, int]:
    """
    Return the coarse indices of the cells that a subsampled fine slice keeps.

    The subsampling keeps the fine cells whose index is a multiple of ``factor``.

    Args:
        fine_slice: A slice of the fine grid.
        factor: Number of fine cells in each coarse cell.

    Returns:
        The coarse indices ``(start, stop)``, with ``stop`` excluded. ``(0, 0)`` when
        the slice keeps no cell.
    """
    start = int(fine_slice.start or 0)
    stop = int(fine_slice.stop if fine_slice.stop is not None else start)
    step = max(1, factor)
    offset = (-start) % step
    first = start + offset
    if first >= stop:
        return 0, 0
    last = first + ((stop - 1 - first) // step) * step
    return first // step, last // step + 1
