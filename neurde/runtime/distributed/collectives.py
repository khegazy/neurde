# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Barrier, object gather and scalar reduction over the default process group.

Each function returns the local value on one rank or with no process group. Modules in
``neurde.io``, ``neurde.normalization``, ``neurde.simulation`` and
``neurde.runtime.control`` call them without needing ``ProcessConfig``. The file stays
below ``process.py``, which imports ``process_group_ready`` from it.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from neurde.utils.device import get_device


def process_group_ready() -> bool:
    """
    Tell whether a default process group exists.

    Returns:
        True when ``torch.distributed`` is available and initialized.
    """
    return dist.is_available() and dist.is_initialized()


def multi_rank_ready(world_size: int) -> bool:
    """
    Tell whether a collective can run over more than one rank.

    Args:
        world_size: The number of ranks of the run.

    Returns:
        True when ``world_size`` exceeds 1 and a default process group exists.
    """
    return world_size > 1 and process_group_ready()


def barrier(world_size: int) -> None:
    """
    Wait until every rank reaches this call.

    On one rank, or with no process group, the function returns at once.

    Args:
        world_size: The number of ranks of the run.
    """
    if multi_rank_ready(world_size):
        dist.barrier()


def gather_across_ranks[T](value: T, *, world_size: int) -> list[T]:
    """
    Gather one picklable object from every rank.

    The call is a collective. Every rank must make it at the same point.

    Args:
        value: The object this rank contributes. It must be picklable and not a tensor.
        world_size: The number of ranks of the run.

    Returns:
        The objects in rank order, ``None`` from a rank included. One rank, or no process
        group, returns ``[value]``.
    """
    if not multi_rank_ready(world_size):
        return [value]
    gathered: list[T] = [value] * world_size  # all_gather_object fills every slot
    dist.all_gather_object(gathered, value)
    return gathered


def all_reduce_scalar(
    value: float,
    *,
    op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
    world_size: int = 1,
    device: str | torch.device | None = "cpu",
) -> float:
    """
    Reduce a scalar over the default process group.

    The reduction runs on a float64 tensor.

    Args:
        value: The scalar this rank contributes.
        op: The reduction operation.
        world_size: The number of ranks of the run. A value of 1 skips the reduction.
        device: The device of the reduction tensor. ``None`` selects CUDA when
            available, else the CPU.

    Returns:
        The reduced scalar. One rank, or no process group, returns ``value`` unchanged.
    """
    if not multi_rank_ready(world_size):
        return value
    t = torch.tensor(value, device=get_device(device), dtype=torch.float64)
    dist.all_reduce(t, op=op)
    return float(t.item())
