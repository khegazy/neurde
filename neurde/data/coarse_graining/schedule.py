# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Lay out the work of a coarse-graining run.

The module holds the MPI communicator, the slices of each rank, the Dask scheduler
context, and chunk sizes aligned to the coarsening factors.

It is separate because both store backends need it, and it needs
``neurde.runtime.distributed`` and not h5py.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neurde.constants import COARSE_GRAIN_ASYNC_STORE_INPUT_BYTES
from neurde.fields import RolloutAxes
from neurde.runtime.distributed.domain import partition_1d, rank_to_coords

if TYPE_CHECKING:
    from neurde.config.task_models import ChunksSpec


def mpi_comm() -> tuple[Any, int, int]:
    """
    Return the MPI world communicator with the rank and the size.

    The function imports mpi4py when called.

    Returns:
        The communicator ``MPI.COMM_WORLD``, the rank of this process, and the number of
        ranks.
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    return comm, int(comm.Get_rank()), int(comm.Get_size())


def local_spatial_slices(
    global_spatial: Sequence[int],
    mesh_shape: Sequence[int],
    rank: int,
    factors: Sequence[int],
) -> list[slice]:
    """
    Compute the fine-grid slices of one rank, aligned to the coarsening factors.

    The ranks split the coarse cells of each axis as evenly as possible. Each slice then
    covers whole coarse cells.

    Args:
        global_spatial: Number of fine cells along each spatial axis.
        mesh_shape: Number of ranks along each spatial axis.
        rank: The rank to compute the slices for.
        factors: Number of fine cells in each coarse cell along each axis.

    Returns:
        One slice of the fine grid for each spatial axis.
    """
    coords = rank_to_coords(rank, mesh_shape)
    slices: list[slice] = []
    for length, parts, coord, factor in zip(
        global_spatial, mesh_shape, coords, factors, strict=True
    ):
        n_coarse = length // factor
        start_c, end_c = partition_1d(n_coarse, parts, coord)
        slices.append(slice(start_c * factor, end_c * factor))
    return slices


def spatial_slicer(
    ndim: int,
    dims: RolloutAxes,
    spatial_slices: Sequence[slice],
) -> tuple[slice, ...]:
    """
    Build an index that selects spatial slices and keeps every other axis whole.

    Args:
        ndim: Number of axes of the array.
        dims: The rollout axes.
        spatial_slices: One slice for each spatial axis.

    Returns:
        The index tuple, with one entry for each of the ``ndim`` axes.
    """
    slicer: list[slice] = [slice(None)] * ndim
    for axis, slc in zip(dims.X, spatial_slices, strict=True):
        slicer[axis] = slc
    return tuple(slicer)


@contextmanager
def dask_scheduler(name: str) -> Generator[None]:
    """
    Set the Dask scheduler inside a ``with`` block.

    Args:
        name: ``threads`` or ``processes`` selects that scheduler. Any other name,
            ``mpi`` included, selects ``sync``.

    Yields:
        Nothing. The scheduler applies inside the block.
    """
    import dask

    if name == "mpi":
        name = "sync"
    if name == "processes":
        with dask.config.set(scheduler="processes"):
            yield
        return
    if name == "threads":
        with dask.config.set(scheduler="threads"):
            yield
        return
    with dask.config.set(scheduler="sync"):
        yield


def aligned_chunks(
    shape: tuple[int, ...],
    dims: RolloutAxes,
    spatial_factors: Sequence[int],
    temporal_factor: int,
    configured: ChunksSpec,
) -> tuple[int, ...]:
    """
    Choose Dask chunk sizes that are multiples of the coarsening factors.

    With ``auto``, each spatial axis gets about 256 cells and the time axis gets one
    window. An explicit mapping names the chunk sizes by axis (``T``, ``X0``, ...). The
    function rounds a size up to a multiple of the factor and caps it at the axis size.

    Args:
        shape: Shape of the array.
        dims: The rollout axes.
        spatial_factors: Block size along each spatial axis.
        temporal_factor: Number of fine steps in each window.
        configured: The ``chunks`` setting: ``auto`` or sizes by axis name.

    Returns:
        The chunk size along each axis.

    Raises:
        ValueError: If the settings are explicit and an axis size is not divisible by
            its factor.
    """
    chunks = list(shape)
    factor_by_axis = {axis: f for axis, f in zip(dims.X, spatial_factors)}
    if temporal_factor > 1:
        factor_by_axis[dims.T] = temporal_factor
    if configured == "auto":
        for axis, factor in factor_by_axis.items():
            size = shape[axis]
            preferred = min(size, max(factor, 256 if axis in dims.X else factor))
            preferred = ((preferred + factor - 1) // factor) * factor
            chunks[axis] = min(size, max(factor, preferred))
        return tuple(chunks)
    name_chunks = {k.upper(): v for k, v in configured.items()}
    for idx, name in enumerate(dims.names):
        if name in name_chunks:
            chunks[idx] = min(shape[idx], max(1, name_chunks[name]))
    for axis, factor in factor_by_axis.items():
        size = shape[axis]
        chunk = chunks[axis]
        chunk = ((chunk + factor - 1) // factor) * factor
        chunks[axis] = min(size, max(factor, chunk))
        if size % factor != 0:
            raise ValueError(
                f"axis {axis} size {size} is not divisible by coarsen factor {factor}"
            )
    return tuple(chunks)


def max_fine_times_for_bytes(
    shape: Sequence[int],
    t_axis: int,
    itemsize: int,
    budget_bytes: int = COARSE_GRAIN_ASYNC_STORE_INPUT_BYTES,
) -> int:
    """
    Compute the largest time window whose uncompressed payload fits a byte budget.

    Args:
        shape: Shape of the array.
        t_axis: Index of the time axis.
        itemsize: Bytes in one element.
        budget_bytes: The byte budget, ``COARSE_GRAIN_ASYNC_STORE_INPUT_BYTES`` by
            default.

    Returns:
        The number of fine time steps, at least 1.
    """
    other = 1
    for i, size in enumerate(shape):
        if i != t_axis:
            other *= size
    bytes_per_t = max(1, other * max(1, itemsize))
    return max(1, budget_bytes // bytes_per_t)


def batched_input_time_chunks(
    n_time: int,
    temporal_factor: int,
    *,
    max_fine_times: int,
) -> tuple[int, ...]:
    """
    Split the time axis into chunks that are multiples of the temporal factor.

    The last chunk holds the remainder.

    Args:
        n_time: Number of fine time steps.
        temporal_factor: Number of fine steps in each window.
        max_fine_times: The most fine steps in one chunk. A chunk holds at least one
            window.

    Returns:
        The chunk sizes. ``(0,)`` when ``n_time`` is not positive.
    """
    tf = max(1, temporal_factor)
    if n_time <= 0:
        return (0,)
    batch = max(tf, (max(1, max_fine_times) // tf) * tf)
    parts: list[int] = []
    remaining = n_time
    while remaining > 0:
        take = min(batch, remaining)
        parts.append(take)
        remaining -= take
    return tuple(parts)


def contiguous_array_chunks(
    shape: tuple[int, ...],
    dims: RolloutAxes,
    spatial_factors: Sequence[int],
    temporal_factor: int,
    configured: ChunksSpec,
    *,
    itemsize: int,
) -> tuple[int | tuple[int, ...], ...]:
    """
    Choose the chunks of a contiguous read, with a time split that fits a byte budget.

    The result is ``aligned_chunks`` with the time axis split by
    ``batched_input_time_chunks``. An explicit ``chunks.T`` setting stays as it is.

    Args:
        shape: Shape of the array.
        dims: The rollout axes.
        spatial_factors: Block size along each spatial axis.
        temporal_factor: Number of fine steps in each window.
        configured: The ``chunks`` setting: ``auto`` or sizes by axis name.
        itemsize: Bytes in one element.

    Returns:
        The chunks along each axis. The time entry is a tuple of chunk sizes unless
        ``chunks.T`` is set.
    """
    base = aligned_chunks(shape, dims, spatial_factors, temporal_factor, configured)
    if configured != "auto":
        keys = {k.upper() for k in configured}
        if "T" in keys:
            return base
    max_fine = max_fine_times_for_bytes(shape, dims.T, itemsize)
    t_parts = batched_input_time_chunks(
        shape[dims.T],
        temporal_factor,
        max_fine_times=max_fine,
    )
    chunks: list[int | tuple[int, ...]] = list(base)
    chunks[dims.T] = t_parts
    return tuple(chunks)
