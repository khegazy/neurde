# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Halo exchange of the rank-local bricks of a decomposed domain.

A field of the live layout ``(B, C, *local)`` is padded on every sharded axis with the
cells of its neighbours (:func:`exchange_halo`). It is stripped back to its core
(:func:`strip_halo`). The partial sums of a rank are reduced over the world
(:func:`sum_across_ranks`).

Solvers, calculators, forcing and physics import these functions to pad and reduce
fields. The file is separate from ``layout.py`` and ``domain.py`` because it alone
issues point-to-point and reduction calls. The layout stays free of
``torch.distributed``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from neurde.runtime.distributed.collectives import multi_rank_ready, process_group_ready
from neurde.runtime.distributed.layout import DomainDecomposition


def _spatial_tensor_axis(tensor_ndim: int, spatial_dims: int, axis: int) -> int:
    return axis + (tensor_ndim - spatial_dims)


def _run_halo_p2p(ops: list[dist.P2POp]) -> None:
    if not ops:
        return
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()


def _exchange_halo_faces(
    *,
    left_send: torch.Tensor,
    right_send: torch.Tensor,
    left_recv: torch.Tensor,
    right_recv: torch.Tensor,
    minus_rank: int | None,
    plus_rank: int | None,
    axis: int,
    domain_decomposition: DomainDecomposition,
) -> None:
    """Fill left/right recv buffers from neighbors (or local wrap / edge copy)."""
    if multi_rank_ready(domain_decomposition.world_size):
        tag_base = 1000 + axis * 20
        t1, t2 = tag_base + 1, tag_base + 2
        my_rank = domain_decomposition.rank

        # Periodic (or 2-rank) axis: minus and plus neighbors are the same rank.
        # A single batch of four isend/irecv to one peer with identical ordering on
        # every rank is a known bad pattern for NCCL (disordered progress / UB).
        # Split into two batches and use complementary S/R ordering across ranks.
        if minus_rank is not None and plus_rank is not None and minus_rank == plus_rank:
            peer = minus_rank
            if my_rank < peer:
                _run_halo_p2p(
                    [
                        dist.P2POp(dist.isend, left_send, peer, tag=t1),
                        dist.P2POp(dist.irecv, left_recv, peer, tag=t2),
                    ]
                )
                _run_halo_p2p(
                    [
                        dist.P2POp(dist.isend, right_send, peer, tag=t2),
                        dist.P2POp(dist.irecv, right_recv, peer, tag=t1),
                    ]
                )
            else:
                _run_halo_p2p(
                    [
                        dist.P2POp(dist.irecv, right_recv, peer, tag=t1),
                        dist.P2POp(dist.isend, right_send, peer, tag=t2),
                    ]
                )
                _run_halo_p2p(
                    [
                        dist.P2POp(dist.irecv, left_recv, peer, tag=t2),
                        dist.P2POp(dist.isend, left_send, peer, tag=t1),
                    ]
                )
        else:
            ops = []
            if minus_rank is not None:
                ops.append(
                    dist.P2POp(
                        dist.isend,
                        left_send,
                        peer=minus_rank,
                        group=None,
                        tag=t1,
                    )
                )
                ops.append(
                    dist.P2POp(
                        dist.irecv,
                        left_recv,
                        peer=minus_rank,
                        group=None,
                        tag=t2,
                    )
                )
            if plus_rank is not None:
                ops.append(
                    dist.P2POp(
                        dist.isend,
                        right_send,
                        peer=plus_rank,
                        group=None,
                        tag=t2,
                    )
                )
                ops.append(
                    dist.P2POp(
                        dist.irecv,
                        right_recv,
                        peer=plus_rank,
                        group=None,
                        tag=t1,
                    )
                )
            _run_halo_p2p(ops)
    else:
        periodic = domain_decomposition.periodic
        if minus_rank is not None:
            left_recv.copy_(right_send if periodic else left_send)
        if plus_rank is not None:
            right_recv.copy_(left_send if periodic else right_send)

    if minus_rank is None:
        left_recv.copy_(left_send)
    if plus_rank is None:
        right_recv.copy_(right_send)


def _fill_halo_axis_inplace(
    padded: torch.Tensor,
    domain_decomposition: DomainDecomposition,
    axis: int,
    *,
    exchanged_axes: set[int],
) -> None:
    """
    Exchange one axis into an already allocated multi-axis padded tensor.

    Axes in ``exchanged_axes`` enter the send and receive slabs at full padded extent,
    so corner and edge ghosts fill through sequential face exchange. Axes not yet
    exchanged use interior-only slabs.

    Raises:
        ValueError: If the padded extent on ``axis`` is not ``local + 2 * halo``.
    """
    spatial_dims = len(domain_decomposition.local_grid)
    halo_widths = list(domain_decomposition.halo_widths)
    halo = halo_widths[axis]
    if halo <= 0:
        return

    tensor_axis = _spatial_tensor_axis(padded.ndim, spatial_dims, axis)
    local_width = domain_decomposition.local_grid[axis]
    if padded.shape[tensor_axis] != local_width + 2 * halo:
        raise ValueError(
            f"padded axis {axis} has extent {padded.shape[tensor_axis]}, "
            f"expected local+2*halo={local_width + 2 * halo}"
        )

    # Cross-section: full extent on already-exchanged axes; interior otherwise.
    base = [slice(None)] * padded.ndim
    for ax in range(spatial_dims):
        if ax == axis:
            continue
        h_ax = halo_widths[ax]
        if h_ax <= 0 or ax in exchanged_axes:
            continue
        t_ax = _spatial_tensor_axis(padded.ndim, spatial_dims, ax)
        local_ax = domain_decomposition.local_grid[ax]
        base[t_ax] = slice(h_ax, h_ax + local_ax)

    left_send_sl = list(base)
    left_send_sl[tensor_axis] = slice(halo, 2 * halo)
    right_send_sl = list(base)
    right_send_sl[tensor_axis] = slice(local_width, halo + local_width)
    left_recv_sl = list(base)
    left_recv_sl[tensor_axis] = slice(0, halo)
    right_recv_sl = list(base)
    right_recv_sl[tensor_axis] = slice(halo + local_width, halo + local_width + halo)

    left_send = padded[tuple(left_send_sl)].contiguous()
    right_send = padded[tuple(right_send_sl)].contiguous()
    left_recv = torch.empty_like(left_send)
    right_recv = torch.empty_like(right_send)

    neighbors = domain_decomposition.axis_neighbors[axis]
    _exchange_halo_faces(
        left_send=left_send,
        right_send=right_send,
        left_recv=left_recv,
        right_recv=right_recv,
        minus_rank=neighbors.minus,
        plus_rank=neighbors.plus,
        axis=axis,
        domain_decomposition=domain_decomposition,
    )

    padded[tuple(left_recv_sl)].copy_(left_recv)
    padded[tuple(right_recv_sl)].copy_(right_recv)


def exchange_halo_axis(
    tensor: torch.Tensor, domain_decomposition: DomainDecomposition, axis: int
) -> torch.Tensor:
    """
    Pad one spatial axis with the cells of the neighbouring ranks.

    The function allocates one new tensor. It returns ``tensor`` unchanged when the
    decomposition is disabled or the halo width on the axis is 0. An axis that the input
    already pads counts as exchanged.

    Args:
        tensor: The field. Its trailing spatial axes carry the local grid, and ``axis``
            has the unpadded local width.
        domain_decomposition: The layout of this rank.
        axis: The spatial axis to pad.

    Returns:
        The padded tensor, with extent ``local + 2 * halo`` on ``axis``.

    Raises:
        ValueError: If the halo width exceeds the local width on ``axis``.
    """
    if not domain_decomposition.enabled:
        return tensor
    halo_widths = list(domain_decomposition.halo_widths)
    halo = halo_widths[axis]
    if halo <= 0:
        return tensor

    spatial_dims = len(domain_decomposition.local_grid)
    tensor_axis = _spatial_tensor_axis(tensor.ndim, spatial_dims, axis)
    local_width = tensor.shape[tensor_axis]
    if halo > local_width:
        raise ValueError(
            f"Halo width ({halo}) cannot exceed local width ({local_width}) on axis {axis}"
        )

    # Axes already padded on the input (sequential per-axis callers).
    exchanged = set()
    for ax in range(spatial_dims):
        if ax == axis:
            continue
        h_ax = halo_widths[ax]
        if h_ax <= 0:
            continue
        t_ax = _spatial_tensor_axis(tensor.ndim, spatial_dims, ax)
        local_ax = domain_decomposition.local_grid[ax]
        if tensor.shape[t_ax] == local_ax + 2 * h_ax:
            exchanged.add(ax)

    padded_shape = list(tensor.shape)
    padded_shape[tensor_axis] = local_width + 2 * halo
    padded = tensor.new_empty(padded_shape)
    core_slice = [slice(None)] * tensor.ndim
    core_slice[tensor_axis] = slice(halo, halo + local_width)
    padded[tuple(core_slice)] = tensor
    _fill_halo_axis_inplace(
        padded, domain_decomposition, axis, exchanged_axes=exchanged
    )
    return padded


def exchange_halo(
    tensor: torch.Tensor, domain_decomposition: DomainDecomposition
) -> torch.Tensor:
    """
    Pad a tensor on all sharded axes with the cells of the neighbouring ranks.

    The function allocates the final padded shape once and copies the interior. It then
    exchanges face slabs in axis order, so corner ghosts fill through sequential faces.
    A loop over ``exchange_halo_axis`` allocates a nearly full brick for each axis. That
    peaks at about 2 to 3 times the local ``Q`` during multi-axis decomposition.

    Args:
        tensor: The field with the unpadded local extent on every spatial axis.
        domain_decomposition: The layout of this rank.

    Returns:
        The padded tensor, or ``tensor`` itself when the decomposition is disabled or no
        sharded axis has a halo.

    Raises:
        ValueError: If the extent of ``tensor`` differs from the local extent on an
            axis, or a halo width exceeds the local width.
    """
    if not domain_decomposition.enabled:
        return tensor

    spatial_dims = len(domain_decomposition.local_grid)
    halo_widths = list(domain_decomposition.halo_widths)
    axes = [ax for ax in domain_decomposition.sharded_axes if halo_widths[ax] > 0]
    if not axes:
        return tensor

    for ax in range(spatial_dims):
        t_ax = _spatial_tensor_axis(tensor.ndim, spatial_dims, ax)
        expected = domain_decomposition.local_grid[ax]
        if tensor.shape[t_ax] != expected:
            raise ValueError(
                f"exchange_halo expected local extent {expected} on axis {ax}, "
                f"got {tensor.shape[t_ax]} (tensor shape {tuple(tensor.shape)})"
            )

    padded_shape = list(tensor.shape)
    for ax in axes:
        t_ax = _spatial_tensor_axis(tensor.ndim, spatial_dims, ax)
        h = halo_widths[ax]
        if h > tensor.shape[t_ax]:
            raise ValueError(
                f"Halo width ({h}) cannot exceed local width ({tensor.shape[t_ax]}) "
                f"on axis {ax}"
            )
        padded_shape[t_ax] = tensor.shape[t_ax] + 2 * h

    padded = tensor.new_empty(padded_shape)
    core_slice = [slice(None)] * tensor.ndim
    for ax in axes:
        h = halo_widths[ax]
        t_ax = _spatial_tensor_axis(tensor.ndim, spatial_dims, ax)
        local = domain_decomposition.local_grid[ax]
        core_slice[t_ax] = slice(h, h + local)
    padded[tuple(core_slice)] = tensor

    exchanged: set[int] = set()
    for axis in axes:
        _fill_halo_axis_inplace(
            padded, domain_decomposition, axis, exchanged_axes=exchanged
        )
        exchanged.add(axis)
    return padded


def strip_halo(
    tensor: torch.Tensor, domain_decomposition: DomainDecomposition
) -> torch.Tensor:
    """
    Remove the halo padding that ``exchange_halo`` adds.

    The function does nothing when the decomposition is disabled or the tensor already
    has the local core shape.

    Args:
        tensor: The padded field.
        domain_decomposition: The layout of this rank.

    Returns:
        A view of the core of ``tensor``, or ``tensor`` itself.

    Raises:
        ValueError: If the extent of ``tensor`` on a sharded axis is neither the local
            extent nor the padded one.
    """
    if not domain_decomposition.enabled:
        return tensor

    spatial_dims = len(domain_decomposition.local_grid)
    halo_widths = list(domain_decomposition.halo_widths)
    sharded = {
        ax
        for ax in domain_decomposition.sharded_axes
        if ax < len(halo_widths) and halo_widths[ax] > 0
    }
    if not sharded:
        return tensor

    core_slice = [slice(None)] * tensor.ndim
    for ax in range(spatial_dims):
        h = halo_widths[ax] if ax in sharded else 0
        if h <= 0:
            continue
        t_ax = _spatial_tensor_axis(tensor.ndim, spatial_dims, ax)
        local = domain_decomposition.local_grid[ax]
        if tensor.shape[t_ax] == local:
            continue
        if tensor.shape[t_ax] != local + 2 * h:
            raise ValueError(
                f"strip_halo expected padded extent {local + 2 * h} on axis {ax}, "
                f"got {tensor.shape[t_ax]}"
            )
        core_slice[t_ax] = slice(h, h + local)
    return tensor[tuple(core_slice)]


@torch.compiler.disable
def sum_across_ranks(
    value: torch.Tensor,
    domain_decomposition: DomainDecomposition | None = None,
) -> torch.Tensor:
    """
    Sum a tensor over all ranks of a decomposed run.

    The function returns ``value`` unchanged when there is no decomposition, it is
    disabled, or the world has one rank.

    Args:
        value: The partial sum of this rank.
        domain_decomposition: The layout of this rank. ``None`` means no decomposition.

    Returns:
        A new tensor that holds the sum over ranks.

    Raises:
        RuntimeError: If the world has several ranks and no process group exists.
    """
    dd = domain_decomposition
    if dd is None or not dd.enabled or dd.world_size <= 1:
        return value
    if not process_group_ready():
        raise RuntimeError("Distributed reduction requires torch.distributed.")
    result = value.clone()
    dist.all_reduce(result)
    return result
