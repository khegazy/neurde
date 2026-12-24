# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the robust statistics of a pre-pass: what a learned model fits once and freezes.

``front_end`` and ``neurde.solver.lbm.collisions.common.learned_scale`` both import this
file, so it sits below them. The model fits the statistics once, on the train split.

A pre-pass reads a few batches and keeps a fixed number of randomly chosen cells from
each. It keeps cells and not whole batches. A field of ``10^6`` cells carries no more
about its distribution than ``10^4`` random ones, and the number kept does not depend on
the grid. The statistics are a median and a median absolute deviation. A tail of
``1e-6`` nonequilibrium spikes does not move them. A mean and a standard deviation, in
contrast, are set by the spikes.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

from neurde.runtime.distributed.collectives import process_group_ready

FALLBACK_QUANTILE = 0.9
"""
The quantile of the deviations that stands in for a median absolute deviation of zero.

A channel with that median is exactly its median in most cells. It is a sparse channel.
"""


class Reservoir:
    """
    The sampled cells of a pre-pass, ``cells_per_batch`` for each batch.

    A batch gives that many cells for each of ``C`` channels. The cells are drawn
    without replacement from the cells of the batch. They are the same cells for every
    channel, so a statistic that couples channels (none yet) could use them.

    Args:
        cells_per_batch: The number of cells that :meth:`add` keeps from each batch.
        seed: The base seed of the sampling. The seed of a batch is this value plus the
            number of batches already added.

    Attributes:
        cells_per_batch: The number of cells kept from each batch.
        seed: The base seed of the sampling.
        chunks: The kept cells of each batch, each of shape ``(C, cells_per_batch)`` in
            float64.
    """

    def __init__(self, cells_per_batch: int, *, seed: int = 0) -> None:
        self.cells_per_batch = cells_per_batch
        self.seed = seed
        self.chunks: list[Tensor] = []

    def add(self, values: Tensor) -> None:
        """
        Keep cells of one batch.

        A batch with fewer cells than ``cells_per_batch`` is padded with ``nan``.

        Args:
            values: The batch, of shape ``(B, C, *grid)``.
        """
        channels = values.shape[1]
        flat = values.detach().movedim(1, 0).reshape(channels, -1)
        n = flat.shape[1]
        generator = torch.Generator(device=flat.device).manual_seed(
            self.seed + len(self.chunks)
        )
        if n > self.cells_per_batch:
            keep = torch.randperm(n, device=flat.device, generator=generator)
            flat = flat[:, keep[: self.cells_per_batch]]
        else:
            flat = torch.nn.functional.pad(flat, (0, self.cells_per_batch - n))
            flat[:, n:] = torch.nan
        self.chunks.append(flat.to(torch.float64))

    @property
    def empty(self) -> bool:
        """Whether no batch has been added."""
        return not self.chunks

    def collect(self) -> Tensor:
        """
        Return the cells of every batch of every rank, and clear the reservoir.

        Returns:
            The cells, of shape ``(C, N)`` in float64. The value ``nan`` is padding.

        Raises:
            ValueError: If no batch has been added.
        """
        if not self.chunks:
            raise ValueError("the pre-pass saw no batch")
        local = torch.cat(self.chunks, dim=1)
        self.chunks = []
        return gather_cells(local)


def gather_cells(local: Tensor) -> Tensor:
    """
    Gather the cells of every rank side by side.

    Every rank must hold the same number of cells. A run with no process group, or with
    one rank, returns its own cells.

    Args:
        local: The cells of this rank, of shape ``(C, N)``.

    Returns:
        The cells of every rank, of shape ``(C, N * ranks)``.
    """
    if not process_group_ready() or dist.get_world_size() == 1:
        return local
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local.contiguous())
    return torch.cat(gathered, dim=1)


def robust_scale(deviation: Tensor) -> tuple[Tensor, Tensor]:
    """
    Return the median of the absolute deviation of each channel, and where it fell back.

    A median of zero (more than half of the cells exactly on the centre) becomes the
    :data:`FALLBACK_QUANTILE` of the deviations. A channel with none stays at one,
    because it is constant and any scale does the same. A ``nan`` or non-finite cell is
    not a cell.

    Args:
        deviation: The absolute deviation of the cells from the centre, of shape
            ``(C, N)``.

    Returns:
        The scale of each channel, of shape ``(C,)``, and a boolean tensor of shape
        ``(C,)`` that is True where the scale fell back.
    """
    deviation = torch.where(
        torch.isfinite(deviation), deviation, torch.full_like(deviation, torch.nan)
    )
    scale = deviation.nanmedian(dim=1).values
    fallback = ~(scale > 0.0)
    if bool(fallback.any()):
        quantile = torch.nanquantile(deviation, FALLBACK_QUANTILE, dim=1)
        scale = torch.where(fallback, quantile, scale)
    degenerate = ~(scale > 0.0)
    return torch.where(degenerate, torch.ones_like(scale), scale), fallback


def robust_center_scale(cells: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """
    Return the median, the robust scale about it, and the channels that fell back.

    Args:
        cells: The cells, of shape ``(C, N)``. Non-finite cells are ignored.

    Returns:
        Three tensors of shape ``(C,)``: the median of each channel (0 for a channel
        with no finite cell), its robust scale, and a boolean flag that is True where
        the scale fell back.
    """
    cells = torch.where(torch.isfinite(cells), cells, torch.full_like(cells, torch.nan))
    center = cells.nanmedian(dim=1).values
    center = torch.where(torch.isfinite(center), center, torch.zeros_like(center))
    scale, fallback = robust_scale((cells - center[:, None]).abs())
    return center, scale, fallback
