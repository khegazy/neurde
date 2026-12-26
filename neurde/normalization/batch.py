# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BatchStandardization, the scheme with the statistics of each batch.

In training it uses the mean and the standard deviation of the batch, and keeps a running
average of both. In eval mode it uses what it learned and not what the batch holds. The
running statistics are buffers. They travel in the checkpoint, and
``neurde.runtime.distributed.ddp`` gives every rank the same ones when a model is wrapped.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.config.common.normalization import BatchNormalizationConfig
from neurde.normalization.scheme import (
    DataNormalizationMismatchError,
    InvertibleNormalization,
    register_normalization,
)
from neurde.runtime.distributed.ddp import RUNNING_STAT_NAMES
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric

RUNNING_MOMENTUM = 0.1
"""Weight of the current batch in the running statistics."""


@register_normalization("batch")
class BatchStandardization(InvertibleNormalization[BatchNormalizationConfig]):
    """
    Centre and scale a tensor to unit standard deviation.

    ``denormalize`` undoes the most recent ``normalize``.

    Args:
        config: The configuration. ``per_channel`` keeps one statistic for each channel;
            otherwise one scalar covers the whole tensor.
        channels: The number of channels of what is normalized.
        numeric: The precision and device of the run.
        output_channels: Must be ``None``: the scheme holds no output side.

    Attributes:
        applied: The mean and the standard deviation that the last ``normalize`` used, or
            ``None`` after they were undone.
    """

    couples_cells: ClassVar[bool] = True

    def __init__(
        self,
        config: BatchNormalizationConfig,
        *,
        channels: int,
        numeric: Numeric,
        output_channels: int | None = None,
    ) -> None:
        super().__init__(
            config, channels=channels, numeric=numeric, output_channels=output_channels
        )
        for name in RUNNING_STAT_NAMES:
            self.register_buffer(name, None)
        self.applied: tuple[Tensor, Tensor] | None = None
        self.register_load_state_dict_pre_hook(BatchStandardization._make_running)

    @staticmethod
    def _make_running(
        module: BatchStandardization,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        *args: object,
    ) -> None:
        """
        Create the running statistics that a checkpoint is about to fill.

        They exist once the scheme has seen a batch in training, and a load rejects a key
        with no buffer. The shape of a buffer is the ``per_channel`` choice. A checkpoint
        whose shape disagrees is refused, because the scheme would run on statistics of a
        kind it does not think it has. One scalar for the variable is always taken,
        because it has the shape of the statistic of a variable with one channel.

        Args:
            module: The scheme that loads the state dict.
            state_dict: The state dict to load.
            prefix: The prefix of the keys of ``module`` in ``state_dict``.
            *args: The remaining arguments of the load hook, which the method ignores.

        Raises:
            DataNormalizationMismatchError: If the shape of a statistic differs from the
                checkpoint.
        """
        for name in RUNNING_STAT_NAMES:
            value = state_dict.get(prefix + name)
            if value is None:
                continue
            existing = getattr(module, name)
            kept = value.dim() >= 2 and value.shape[1] != 1
            if existing is None and not (kept and not module.config.per_channel):
                setattr(module, name, torch.empty_like(value))
            elif existing is None or existing.shape != value.shape:
                raise DataNormalizationMismatchError(
                    f"{prefix + name!r} has the shape {tuple(value.shape)} in the "
                    "checkpoint, and the model is composed with "
                    f"per_channel={module.config.per_channel}, so the two disagree."
                )

    @override
    def normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """
        Return ``(x − mean) / std``, and in training update the running statistics.

        Args:
            x: The tensor, shape ``(B, C, *grid)``.
            output: Must be False: the scheme holds no output side.
            cells: The cells that the statistics are taken over, a boolean tensor of shape
                ``(B, 1, *grid)``, or ``None`` for all. Every cell is normalized.

        Returns:
            The normalized tensor, of the same shape and dtype.
        """
        del output
        running = [getattr(self, name) for name in RUNNING_STAT_NAMES]
        if not self.training and running[0] is not None:
            mean, std = running
        else:
            dims = [0, *range(2, x.dim())] if self.config.per_channel else None
            if cells is None:
                mean = x.mean(dim=dims, keepdim=True)
                std = x.std(dim=dims, keepdim=True)
            else:
                # The left-out cells take the mean, so they add no deviation, and the
                # deviation is rescaled to the number of cells that count. The number of
                # cells stays out of the shapes, so a compiled step keeps one graph.
                each = 1 if self.config.per_channel else x.shape[1]
                count = cells.sum() * each
                total = cells.numel() * each
                mean = torch.where(cells, x, 0.0).sum(
                    dim=dims, keepdim=True
                ) / count.clamp_min(1)
                std = torch.where(cells, x, mean).std(dim=dims, keepdim=True)
                std = std * ((total - 1) / (count - 1).clamp_min(1)).sqrt().to(x.dtype)
        self.applied = (mean, std)
        if self.training:
            for name, old, new in zip(
                RUNNING_STAT_NAMES, running, self.applied, strict=True
            ):
                blended = (
                    new.clone().detach()
                    if old is None
                    else (1 - RUNNING_MOMENTUM) * old + RUNNING_MOMENTUM * new.detach()
                )
                setattr(self, name, blended)
        return (x - mean) / divisor(std)

    @override
    def denormalize(self, z: Tensor) -> Tensor:
        """
        Undo the most recent ``normalize``.

        Args:
            z: The normalized tensor.

        Returns:
            ``z std + mean``.

        Raises:
            RuntimeError: If no ``normalize`` is left to undo.
        """
        if self.applied is None:
            raise RuntimeError("batch.denormalize has no normalize to undo")
        (mean, std), self.applied = self.applied, None
        return z * divisor(std) + mean


def divisor(std: Tensor) -> Tensor:
    """
    Return the standard deviation, floored at the ``eps`` of its dtype.

    A constant field has no spread, and it divides by ``eps`` and not by 0. A spread below
    ``eps`` is noise in the dtype, so the floor leaves every other spread unchanged.

    Args:
        std: The standard deviation, any shape.

    Returns:
        The divisor, of the same shape.
    """
    return std.clamp_min(dtype_eps(std))
