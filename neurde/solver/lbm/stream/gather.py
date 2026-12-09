# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The gather functions of the pull-streaming step of the lattice Boltzmann solver.

The file holds ``flat_pull_index``, ``pull_flat``, ``gather_pulled`` and
``gather_pulled_dd_sequential``. Each pulls a population from the cells its links come
from, on one rank or under domain decomposition.

``StandardStream`` imports them. They are functions on tensors with no state, so they
sit apart from the stream module that owns the tables.
"""

from __future__ import annotations

import math

import torch

from neurde.utils.tensor import apply_axis_periodicity

# PyTorch 2.8+ accepts int32 for gather / advanced index; int32 halves stored
# tables vs int64. Values only need [0, padded_extent).
_DEFAULT_INDEX_DTYPE = torch.int32


def flat_pull_index(spatial_indices: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """
    Build the position that each link of each cell pulls from in a flattened population.

    The position is in a flattened ``(Q, *grid)`` population, ``q * N + flat(cell)``,
    where ``N`` is the number of cells. One table and one ``index_select``
    (:func:`pull_flat`) replace the batch, channel and ``D`` axis tables of an advanced
    index. The advanced index compiles to a kernel two orders of magnitude off the memory
    floor on a 3-D grid. The table is ``int32`` when the population is small enough to be
    addressed by it, which halves the table.

    Args:
        spatial_indices: The per-axis tables ``(1, Q, *grid)`` of a pull on the grid. The
            source has the destination's extent.

    Returns:
        The flat table, ``(Q * prod(grid),)``.
    """
    first = spatial_indices[0]
    num_links = first.shape[1]
    grid = tuple(first.shape[2:])
    cells = math.prod(grid)
    position = torch.zeros_like(first[0], dtype=torch.int64)
    for axis, extent in enumerate(grid):
        position = position * extent + spatial_indices[axis][0]
    link = torch.arange(num_links, device=first.device).view(
        num_links, *([1] * len(grid))
    )
    flat = (position + link * cells).reshape(-1)
    if num_links * cells <= torch.iinfo(_DEFAULT_INDEX_DTYPE).max:
        flat = flat.to(_DEFAULT_INDEX_DTYPE)
    return flat


def pull_flat(src: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    """
    Pull *src* through the table of :func:`flat_pull_index`.

    Args:
        src: The populations, ``(B, Q, *grid)``.
        flat: The flat table of the pull.

    Returns:
        The pulled populations, same shape as *src*.
    """
    batch = src.shape[0]
    return torch.index_select(src.reshape(batch, -1), 1, flat).reshape(src.shape)


def gather_pulled(
    src: torch.Tensor,
    *,
    batch_indices: torch.Tensor,
    q_indices: torch.Tensor,
    spatial_indices: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """
    Pull-stream *src* onto the cells of a halo-padded domain with one advanced index.

    One advanced index covers all ``Q`` links. It needs more peak VRAM than the sequential
    :func:`gather_pulled_dd_sequential`. The index tensors are the domain-decomposition
    tables of ``build_dd_streaming_source_indices``. *src* is halo-padded, while the index
    tensors and the result are sized to the rank-local interior.

    Args:
        src: The collided populations, ``(B, Q, *padded)``, with the halo.
        batch_indices: The batch index of each element, ``(B, Q, *local)``.
        q_indices: The link index of each element, ``(B, Q, *local)``.
        spatial_indices: Per axis, the cell each link is pulled from, ``(B, Q, *local)``.

    Returns:
        The pulled populations, ``(B, Q, *local)``.
    """
    return src[batch_indices, q_indices, *spatial_indices]


def gather_pulled_dd_sequential(
    src: torch.Tensor,
    *,
    lattice_units: torch.Tensor,
    local_grid: list[int] | tuple[int, ...],
    halo_widths: list[int],
    sharded_axes: list[int] | set[int],
    sign: int = -1,
    index_dtype: torch.dtype = _DEFAULT_INDEX_DTYPE,
    periodic_axes: frozenset[int] | set[int] | list[int] | None = None,
) -> torch.Tensor:
    """
    Pull-stream *src* on a decomposed domain without ``(B, Q, *local)`` tables.

    Per lattice velocity, the function builds broadcastable 1-D axis indices ``(n_d, 1,
    ...)`` and ``(1, n_d, ...)``. The storage is ``O(sum n_d)`` and not ``O(Q * prod n_d)``
    per axis. The wrap rules on non-sharded axes match ``build_dd_streaming_source_indices``.

    Args:
        src: The collided populations, ``(B, Q, *padded)``, with the halo.
        lattice_units: The integer links of the lattice, ``(Q, D)``.
        local_grid: The cells per axis of the rank-local interior.
        halo_widths: The halo width per axis. An empty list means no halo.
        sharded_axes: The axes that the decomposition splits.
        sign: ``-1`` pulls from ``x - e`` and ``1`` from ``x + e``.
        index_dtype: The integer type of the indices.
        periodic_axes: The axes that wrap. None means all non-sharded axes wrap. An empty
            frozenset clamps every non-sharded axis.

    Returns:
        The pulled populations, ``(B, Q, *local)``.

    Raises:
        ValueError: If *sign* is not -1 or 1, or if the dimensions of *src*,
            *lattice_units*, *local_grid* and *halo_widths* disagree.
    """
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or 1, got {sign!r}")

    batch_size = src.shape[0]
    q = src.shape[1]
    local = tuple(local_grid)
    n_dims = len(local)
    if src.shape[1] != lattice_units.shape[0]:
        raise ValueError(
            f"src Q={src.shape[1]} != lattice_units Q={lattice_units.shape[0]}"
        )
    if lattice_units.shape[1] != n_dims:
        raise ValueError(
            f"lattice_units D={lattice_units.shape[1]} != local_grid D={n_dims}"
        )

    halo = list(halo_widths)
    if len(halo) == 0:
        halo = [0] * n_dims
    if len(halo) != n_dims:
        raise ValueError(
            f"Expected {n_dims} halo widths for local grid {local}, got {len(halo)}"
        )
    sharded = set(sharded_axes)
    if periodic_axes is None:
        periodic: set[int] | None = None
    else:
        periodic = set(periodic_axes)

    device = src.device
    units = lattice_units.to(device=device, dtype=index_dtype)

    coords_1d: list[torch.Tensor] = []
    for dim_idx, n in enumerate(local):
        c = torch.arange(n, device=device, dtype=index_dtype) + halo[dim_idx]
        view = [1] * n_dims
        view[dim_idx] = n
        coords_1d.append(c.view(*view))

    batch_view = torch.arange(batch_size, device=device, dtype=index_dtype).view(
        batch_size, *([1] * n_dims)
    )

    out = src.new_empty(batch_size, q, *local)
    for qi in range(q):
        spatial_q: list[torch.Tensor] = []
        for dim_idx in range(n_dims):
            shift = units[qi, dim_idx]
            idx = coords_1d[dim_idx] - shift if sign < 0 else coords_1d[dim_idx] + shift
            if dim_idx not in sharded:
                wrap = periodic is None or dim_idx in periodic
                idx = apply_axis_periodicity(idx, local[dim_idx], periodic=wrap)
            spatial_q.append(idx)
        out[:, qi] = src[batch_view, qi, *spatial_q]
    return out
