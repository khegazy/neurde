# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Wrapping a model for data-parallel training without broadcasting its buffers.

``DistributedDataParallel`` broadcasts every buffer from rank 0 at each forward by
default. That is right for buffers that every rank must share. It is wrong for two kinds
of buffer in this repository.

* **Rank-local geometry.** Under domain decomposition each rank owns a different slice.
  Its masks, slice indices and immersed-obstacle markers differ by construction.
  Broadcasting the buffers of rank 0 gives every rank the wrong subdomain.
* **Data-normalization running statistics.** Each is an exponential moving average of
  what its rank has seen. Broadcasting them at each forward discards the history of
  every rank but rank 0. It does so often enough to look like noise and not like a bug.

So the wrapper switches the broadcast off and synchronizes the statistics once, at wrap
time. Every rank starts from the same numbers and then accumulates its own, as an
average over a sharded stream does. The training setup calls ``wrap_ddp``. The file is
separate from ``process.py`` because it knows models and buffers, and ``process.py``
knows only ranks and devices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from neurde.runtime.distributed.collectives import process_group_ready

if TYPE_CHECKING:
    import torch.nn as nn

    from neurde.runtime.distributed.process import ProcessConfig

RUNNING_STAT_NAMES: tuple[str, str] = ("data_running_mean", "data_running_std")
"""
The names of the buffers that hold a model's own data-normalization history.

The ``batch`` scheme (``neurde.normalization.batch``) registers them. They differ from the
``running_mean`` and ``running_var`` of PyTorch's ``BatchNorm`` layers, which are no such
history.
"""


def running_stat_buffers(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """
    List the data-normalization running statistics of a model.

    Args:
        model: The module whose buffers are searched.

    Returns:
        The ``(qualified name, buffer)`` pairs. A buffer matches when the last part of
        its name is an entry of ``RUNNING_STAT_NAMES``.
    """
    return [
        (name, buffer)
        for name, buffer in model.named_buffers()
        if name.rsplit(".", 1)[-1] in RUNNING_STAT_NAMES
    ]


def broadcast_running_stats(model: nn.Module, *, src: int = 0) -> None:
    """
    Give every rank the same starting statistics, once.

    The caller runs it at wrap time and not at each forward. After it the ranks diverge
    on purpose, because each averages over the samples it sees. Without a process group
    the function does nothing.

    Args:
        model: The module whose running statistics are broadcast.
        src: The rank whose statistics every rank receives.
    """
    if not process_group_ready():
        return
    for _, buffer in running_stat_buffers(model):
        dist.broadcast(buffer, src=src)


def wrap_ddp[M: nn.Module](
    model: M,
    process_config: ProcessConfig,
) -> M | DistributedDataParallel:
    """
    Wrap a model for data-parallel training, or return it unchanged.

    The model must already be bound. Its buffers must exist and its rank-local geometry
    must be in place, because ``DistributedDataParallel`` records what it finds at
    construction.

    Args:
        model: The module to wrap.
        process_config: The config of this process. The wrapper binds
            ``cuda_device_index`` when it is set. A CPU run has none.

    Returns:
        The wrapped module, with the buffer broadcast off. The module itself when
        ``process_config.is_distributed`` is false.
    """
    if not process_config.is_distributed:
        return model
    broadcast_running_stats(model)
    index = process_config.cuda_device_index
    return DistributedDataParallel(
        model,
        device_ids=None if index is None else [index],
        broadcast_buffers=False,
    )


__all__ = [
    "RUNNING_STAT_NAMES",
    "broadcast_running_stats",
    "running_stat_buffers",
    "wrap_ddp",
]
