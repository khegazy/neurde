# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Source-index tables of a stream on a decomposed domain.

For every lattice link, the tables give the cell that its population is pulled from
(``sign=-1``) or pushed to (``sign=+1``) in the halo-padded brick of a rank, by axis.
Sharded axes read across the halo. The other axes wrap or clamp as the boundary says.

It is separate from `link_indices.py`, which builds the same tables without a halo. The
LBM stream and the calculators import it, and it needs the domain decomposition of the
runtime, which `link_indices.py` does not.
"""

from __future__ import annotations

import torch

from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.utils.tensor import apply_axis_periodicity


def build_dd_streaming_source_indices(
    *,
    batch_size: int,
    lattice_units: torch.Tensor,
    device: torch.device,
    local_grid: list[int] | tuple[int, ...],
    halo_widths: list[int],
    sharded_axes: list[int],
    sign: int = -1,
    periodic_axes: frozenset[int] | set[int] | list[int] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """
    Build the advanced-index tensors of a stream on one rank, with a halo-padded source.

    Each index table has shape ``(B, Q, *local)`` and dtype ``int32``. That is enough
    for the padded tile extents, because PyTorch 2.8 and later accept ``int32`` in
    advanced indexing and in gather. For the pull stream in the hot path, use
    :func:`neurde.solver.lbm.stream.gather.gather_pulled_dd_sequential` instead. It never
    allocates these large tables.

    Lattice vorticity uses the ``plus`` branch of the global stream. It must use
    ``sign=+1`` with a halo-padded velocity field, so that sharded axes do not wrap
    inside the tile of the rank. If you need only the batch-0 slice, use
    :func:`dd_plus_shift_indices`.

    Args:
        batch_size: The number of simulations ``B`` in the batch.
        lattice_units: The integer link offsets, shape ``(Q, D)``.
        device: The device of the tables.
        local_grid: The cells of the rank along each axis, without halos.
        halo_widths: The halo width along each axis, in cells. An empty list means no
            halo.
        sharded_axes: The axes along which more than one rank holds cells.
        sign: ``-1`` gives ``coords - lattice_shift``, the pull or ``minus`` stencil.
            ``+1`` gives ``coords + lattice_shift``, the ``plus`` stencil.
        periodic_axes: The unsharded axes that wrap with ``%``. `None` wraps every
            unsharded axis. An empty collection clamps every unsharded axis, as open
            faces do.

    Returns:
        A tuple of two elements. The first is the channel index table
        ``(B, Q, *local)``. The second holds one source index table ``(B, Q, *local)``
        for each spatial axis.

    Raises:
        ValueError: If ``halo_widths`` is not empty and its length is not the number of
            axes, or if ``sign`` is neither -1 nor 1.
    """
    target_spatial_grid = tuple(local_grid)
    n_dims = len(target_spatial_grid)
    q = lattice_units.shape[0]

    q_indices = torch.arange(q, device=device, dtype=torch.int32).view(
        *([1, q] + [1] * n_dims)
    )
    q_indices = q_indices.expand(batch_size, q, *target_spatial_grid)

    halo_widths = list(halo_widths)
    if len(halo_widths) == 0:
        halo_widths = [0] * n_dims
    if len(halo_widths) != n_dims:
        raise ValueError(
            f"Expected {n_dims} halo widths for local grid {target_spatial_grid}, "
            f"got {len(halo_widths)}"
        )
    if sign not in (-1, 1):
        raise ValueError(f"sign must be -1 or 1, got {sign!r}")
    if periodic_axes is None:
        periodic: set[int] | None = None
    else:
        periodic = set(periodic_axes)

    # Integer shifts avoid fp64 (coords - float_units) → .long() double alloc.
    units = lattice_units.to(device=device, dtype=torch.int32)

    source_indices_by_axis: list[torch.Tensor] = []
    for dim_idx in range(n_dims):
        dim_size = target_spatial_grid[dim_idx]
        coords = (
            torch.arange(dim_size, device=device, dtype=torch.int32)
            + halo_widths[dim_idx]
        )
        # coords should only carry the spatial axis extent here; Q is introduced
        # by lattice_shift broadcasting.
        view_shape = [1, 1] + [1] * n_dims
        view_shape[2 + dim_idx] = dim_size
        coords = coords.view(*view_shape)
        lattice_shift = units[:, dim_idx].view(*([1, q] + [1] * n_dims))
        if sign < 0:
            src_indices = coords - lattice_shift
        else:
            src_indices = coords + lattice_shift
        if dim_idx not in sharded_axes:
            wrap = periodic is None or dim_idx in periodic
            src_indices = apply_axis_periodicity(
                src_indices, target_spatial_grid[dim_idx], periodic=wrap
            )
        src_indices = src_indices.expand(batch_size, q, *target_spatial_grid)
        source_indices_by_axis.append(src_indices)

    return q_indices, tuple(source_indices_by_axis)


def dd_plus_shift_indices(
    domain_decomposition: DomainDecomposition,
    *,
    lattice_units: torch.Tensor,
    device: torch.device,
    periodic_axes: frozenset[int] | None = None,
) -> list[torch.Tensor]:
    """
    Build the plus-stencil indices of a decomposed domain, one table per axis.

    The tables have shape ``(Q, *local)``. The function builds the halo-padded
    ``sign=+1`` source indices with ``batch_size=1`` and returns the batch-0 slice of
    each axis. Lattice diagnostics (vorticity, curl, div B) use this shape on the
    single-rank path.

    Args:
        domain_decomposition: The layout of the decomposed domain.
        lattice_units: The integer link offsets, shape ``(Q, D)``.
        device: The device of the tables.
        periodic_axes: The unsharded axes that wrap. ``None`` wraps every unsharded axis.

    Returns:
        One ``(Q, *local)`` table for each spatial axis.
    """
    _, shift_tuple = build_dd_streaming_source_indices(
        batch_size=1,
        lattice_units=lattice_units.to(device=device),
        device=device,
        local_grid=tuple(domain_decomposition.local_grid),
        halo_widths=list(domain_decomposition.halo_widths),
        sharded_axes=list(domain_decomposition.sharded_axes),
        sign=1,
        periodic_axes=periodic_axes,
    )
    return [t[0] for t in shift_tuple]
