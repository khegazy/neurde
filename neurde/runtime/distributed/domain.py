# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Decomposition of a grid over the ranks of a run, and the slices each rank owns.

The file builds a ``DomainDecomposition`` from the process config and the
``DomainDecompositionConfig``. It finds the brick each rank owns, the neighbours of the
rank and the slice of a global array that is its own. It is separate from ``layout.py``
so that the record stays free of ``ProcessConfig`` and of the config model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import overload

import torch

from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.runtime.distributed.layout import AxisNeighbors, DomainDecomposition
from neurde.runtime.distributed.process import ProcessConfig


def partition_1d(length: int, parts: int, coord: int) -> tuple[int, int]:
    """
    Return the cell range of one part of a split axis.

    The first ``length % parts`` parts hold one cell more than the others.

    Args:
        length: The number of cells on the axis.
        parts: The number of parts, one for each rank along the axis.
        coord: The index of the part, from 0 to ``parts - 1``.

    Returns:
        The pair ``(start, end)``. The range ``[start, end)`` is half open.
    """
    base, remainder = divmod(length, parts)
    start = coord * base + min(coord, remainder)
    return start, start + base + (coord < remainder)


def _factorize(n: int) -> list[int]:
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def infer_mesh_shape(global_grid: list[int], world_size: int) -> list[int]:
    """
    Choose the number of ranks along each axis.

    Each prime factor of ``world_size``, largest first, goes on the axis with the most
    cells left per part.

    Args:
        global_grid: The number of cells along each axis of the whole domain.
        world_size: The number of ranks.

    Returns:
        The number of ranks along each axis. Their product is ``world_size``.
    """
    mesh = [1] * len(global_grid)
    cells = [float(g) for g in global_grid]
    for factor in sorted(_factorize(world_size), reverse=True):
        dim = max(range(len(cells)), key=cells.__getitem__)
        mesh[dim] *= factor
        cells[dim] /= factor
    return mesh


def _normalize_mesh_shape(
    global_grid: list[int], world_size: int, config: DomainDecompositionConfig
) -> list[int]:
    N_dims = len(global_grid)
    if config.mesh_shape is not None:
        mesh_shape = list(config.mesh_shape)
        if len(mesh_shape) != N_dims:
            raise ValueError(
                f"mesh_shape length ({len(mesh_shape)}) must match "
                f"spatial dims ({N_dims})"
            )
        prod = 1
        for val in mesh_shape:
            prod *= val
        if prod != world_size:
            raise ValueError(
                f"mesh_shape product ({prod}) must equal world_size ({world_size})"
            )
        return mesh_shape

    if config.axis is not None:
        axis = config.axis + N_dims if config.axis < 0 else config.axis
        if axis < 0 or axis >= N_dims:
            raise ValueError(
                f"Invalid decomposition axis {axis} for grid {global_grid}"
            )
        mesh_shape = [1] * N_dims
        mesh_shape[axis] = world_size
        return mesh_shape

    return infer_mesh_shape(global_grid, world_size)


def rank_to_coords(rank: int, mesh_shape: Sequence[int]) -> list[int]:
    """
    Convert a rank to its coordinates in the rank mesh.

    The last axis varies fastest.

    Args:
        rank: The rank of the process.
        mesh_shape: The number of ranks along each axis.

    Returns:
        The coordinate of the rank along each axis.
    """
    coords = []
    rem = rank
    for dim in reversed(mesh_shape):
        coords.append(rem % dim)
        rem //= dim
    return list(reversed(coords))


def _coords_to_rank(coords: Iterable[int], mesh_shape: Iterable[int]) -> int:
    rank = 0
    for coord, dim in zip(coords, mesh_shape):
        rank = rank * dim + coord
    return rank


def _normalize_halo_widths(
    config: DomainDecompositionConfig, mesh_shape: list[int]
) -> list[int]:
    N_dims = len(mesh_shape)
    halo_value = config.halo_width if config.halo_width is not None else 1
    if isinstance(halo_value, (list, tuple)):
        halo_widths = list(halo_value)
        if len(halo_widths) != N_dims:
            raise ValueError(
                f"halo_width length ({len(halo_widths)}) must match N_dims ({N_dims})."
            )
    else:
        halo_widths = [halo_value if mesh_shape[d] > 1 else 0 for d in range(N_dims)]

    for dim in range(N_dims):
        if mesh_shape[dim] == 1:
            halo_widths[dim] = 0
    for h in halo_widths:
        if h < 0:
            raise ValueError(f"halo widths must be >= 0, got {halo_widths}")
    return halo_widths


def build_domain_decomposition(
    global_grid: list[int],
    process_config: ProcessConfig,
    decomposition_config: DomainDecompositionConfig | None = None,
    periodic: bool = False,
) -> DomainDecomposition:
    """
    Build the rank-local decomposition of a grid.

    The function shards along any number of Cartesian axes, set by the ``mesh_shape`` or
    the ``axis`` of the config. A mesh shape or axis that does not fit the grid or the
    world size raises ``ValueError``. A single-rank call can leave the decomposition
    disabled. It then gets a stub with ``enabled=False``.

    Args:
        global_grid: The number of cells along each axis of the whole domain.
        process_config: The config of this process. It supplies the rank and the world
            size.
        decomposition_config: The ``domain_decomposition:`` block. ``None`` takes the
            defaults of ``DomainDecompositionConfig``.
        periodic: Whether the faces wrap, so that the end ranks of an axis are
            neighbours.

    Returns:
        The decomposition of this rank. The master rank prints its slice first when
        ``decomposition_config.print_topology`` is true.

    Raises:
        ValueError: If ``world_size`` exceeds 1 and the config is not enabled. Otherwise
            every rank would own the full grid.
    """
    config = (
        DomainDecompositionConfig()
        if decomposition_config is None
        else decomposition_config
    )
    world_size = process_config.world_size
    N_dims = len(global_grid)

    if world_size > 1 and not config.enabled:
        raise ValueError(
            "world_size > 1 requires domain_decomposition.enabled=true "
            "to avoid redundant per-rank full-domain work."
        )

    if not config.enabled or world_size == 1:
        layout = DomainDecomposition.disabled(
            global_grid=global_grid,
            rank=process_config.rank,
            world_size=world_size,
            periodic=periodic,
        )
    else:
        mesh_shape = _normalize_mesh_shape(global_grid, world_size, config)
        mesh_coords = rank_to_coords(process_config.rank, mesh_shape)
        sharded_axes = [idx for idx, size in enumerate(mesh_shape) if size > 1]
        halo_widths = _normalize_halo_widths(config, mesh_shape)

        bounds = [
            partition_1d(global_grid[dim], mesh_shape[dim], mesh_coords[dim])
            for dim in range(N_dims)
        ]
        global_start = tuple(start for start, _ in bounds)
        global_end = tuple(end for _, end in bounds)

        def neighbour(dim: int, step: int) -> int | None:
            """The rank one part along *dim* (``None`` past a non-periodic face)."""
            coord = mesh_coords[dim] + step
            if periodic:
                coord %= mesh_shape[dim]
            elif not 0 <= coord < mesh_shape[dim]:
                return None
            return _coords_to_rank(
                [*mesh_coords[:dim], coord, *mesh_coords[dim + 1 :]], mesh_shape
            )

        layout = DomainDecomposition(
            enabled=True,
            rank=process_config.rank,
            world_size=world_size,
            periodic=periodic,
            mesh_shape=tuple(mesh_shape),
            mesh_coords=tuple(mesh_coords),
            sharded_axes=tuple(sharded_axes),
            halo_widths=tuple(halo_widths),
            global_grid=tuple(global_grid),
            local_grid=tuple(end - start for start, end in bounds),
            global_start=global_start,
            global_end=global_end,
            spatial_slice=tuple(slice(start, end) for start, end in bounds),
            axis_neighbors=tuple(
                AxisNeighbors(None, None)
                if mesh_shape[dim] == 1
                else AxisNeighbors(neighbour(dim, -1), neighbour(dim, 1))
                for dim in range(N_dims)
            ),
        )

    if config.print_topology and process_config.is_master:
        print(layout.topology_line())
    return layout


def slice_tensor_to_local_domain(
    value: torch.Tensor, domain_decomposition: DomainDecomposition, spatial_dims: int
) -> torch.Tensor:
    """
    Slice a tensor to the cells that a rank owns.

    The function returns ``value`` unchanged in three cases. The decomposition is
    disabled, the tensor has fewer dimensions than ``spatial_dims``, or its trailing
    dimensions differ from the global grid.

    Args:
        value: The tensor. Its trailing ``spatial_dims`` axes can span the global grid.
        domain_decomposition: The layout of this rank.
        spatial_dims: The number of trailing spatial axes of ``value``.

    Returns:
        The slice of ``value`` on ``domain_decomposition.spatial_slice``, or ``value``
        itself.
    """
    if not domain_decomposition.enabled:
        return value
    if value.ndim < spatial_dims:
        return value
    if tuple(value.shape[-spatial_dims:]) != tuple(domain_decomposition.global_grid):
        return value
    return value[(..., *domain_decomposition.spatial_slice)]


@overload
def slice_collection_to_local_domain(
    collection: torch.Tensor,
    domain_decomposition: DomainDecomposition,
    spatial_dims: int,
) -> torch.Tensor: ...


@overload
def slice_collection_to_local_domain[T](
    collection: T, domain_decomposition: DomainDecomposition, spatial_dims: int
) -> T: ...


def slice_collection_to_local_domain(
    collection: object, domain_decomposition: DomainDecomposition, spatial_dims: int
) -> object:
    """
    Slice every tensor in a nested collection to the cells that a rank owns.

    The function recurses through mappings, lists and tuples and returns any other leaf
    unchanged. A carrier partition (`PartitionView`) is a mapping and not a dict. The
    function slices it like one.

    Args:
        collection: A tensor, or a mapping, list or tuple that holds tensors.
        domain_decomposition: The layout of this rank.
        spatial_dims: The number of trailing spatial axes of each tensor.

    Returns:
        The collection with each tensor sliced. Each mapping comes back as a dict.
    """
    if isinstance(collection, torch.Tensor):
        return slice_tensor_to_local_domain(
            collection, domain_decomposition, spatial_dims
        )
    if isinstance(collection, Mapping):
        return {
            key: slice_collection_to_local_domain(
                val, domain_decomposition, spatial_dims
            )
            for key, val in collection.items()
        }
    if isinstance(collection, list):
        return [
            slice_collection_to_local_domain(item, domain_decomposition, spatial_dims)
            for item in collection
        ]
    if isinstance(collection, tuple):
        return tuple(
            slice_collection_to_local_domain(item, domain_decomposition, spatial_dims)
            for item in collection
        )
    return collection


def owned_cell_slices(
    domain_decomposition: DomainDecomposition | None,
    n_dims: int,
) -> tuple[slice, ...]:
    """
    Return the slices of the cells that a rank owns on a halo-padded field.

    Without a decomposition, or with it disabled, the rank owns the full local grid.
    With halos, each axis excludes the halo width, so reductions do not double-count
    faces.

    Args:
        domain_decomposition: The layout. ``None`` means no decomposition.
        n_dims: The number of spatial axes.

    Returns:
        One slice for each of the ``n_dims`` axes.

    Raises:
        ValueError: If the number of halo widths differs from ``n_dims``, or a width is
            negative.
    """
    dd = domain_decomposition
    if dd is None or not dd.enabled:
        return (slice(None),) * n_dims
    halo_widths = list(dd.halo_widths)
    if len(halo_widths) != n_dims:
        raise ValueError(
            f"halo_widths length ({len(halo_widths)}) must match n_dims ({n_dims})."
        )
    slices: list[slice] = []
    for h in halo_widths:
        if h < 0:
            raise ValueError(f"halo widths must be >= 0, got {halo_widths}")
        slices.append(slice(h, -h) if h else slice(None))
    return tuple(slices)
