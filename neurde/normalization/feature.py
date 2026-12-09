# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Centre and scale the variables of a model's inputs to unit standard deviation.

``Normalize`` is the only importer. This file holds the arithmetic of the batch
normalization and the names of its running buffers. They have no model state, so the
model class stays short and a test can use them alone.

The normalization is the machine-learning one that a model applies to its own inputs.
Each variable is centred and scaled to unit standard deviation. It is a property of the
model, not of the data. Two models in one step can want different ones, and each undoes
only its own. Running statistics are module buffers. They travel in the checkpoint, and
a model in eval mode uses what it learned and not what the batch holds.

Time channels are excluded. They are clocks and not fields, and scaling them would
corrupt a resume, which recovers ``t0`` from ``time``. The unit transform excludes them
through the units table. This file has no table to consult, so it excludes them by name.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from neurde.fields.constants import TIME_KEYS
from neurde.utils.tensor import dtype_eps

RUNNING_MOMENTUM = 0.1
"""Weight of the current batch in the running statistics."""


def is_normalizable(value: object) -> bool:
    """
    Tell whether batch statistics mean anything for a leaf.

    Args:
        value: The leaf of a partition.

    Returns:
        True for a floating-point tensor with at least two dimensions.
    """
    return isinstance(value, Tensor) and value.is_floating_point() and value.dim() >= 2


def batch_statistics(value: Tensor, *, channel_dependent: bool) -> dict[str, Tensor]:
    """
    Compute the mean and the standard deviation of one variable.

    With ``channel_dependent``, the method keeps the channel axis (axis 1) and reduces
    the others, so a vector field gets one statistic for each component. Otherwise one
    statistic covers the whole variable.

    Args:
        value: The variable, of shape ``(B, C, *grid)``.
        channel_dependent: Whether to keep one statistic for each channel.

    Returns:
        The ``mean`` and ``std`` tensors. They keep the reduced dimensions with size 1,
        so they broadcast against ``value``.
    """
    if channel_dependent:
        dims = [0, *range(2, value.dim())]
    else:
        dims = list(range(value.dim()))
    return {
        "mean": value.mean(dim=dims, keepdim=True),
        "std": value.std(dim=dims, keepdim=True),
    }


def scale(stats: Mapping[str, Tensor]) -> Tensor:
    """
    Return the divisor of a variable: its standard deviation, floored at ``eps``.

    A constant field has no spread, and it divides by ``eps`` and not by 0. A spread
    below ``eps`` is noise in the dtype, so the floor leaves every other spread
    unchanged.

    Args:
        stats: The statistics of the variable, with the key ``std``.

    Returns:
        The standard deviation, clamped to at least ``dtype_eps`` of its dtype.
    """
    return stats["std"].clamp_min(dtype_eps(stats["std"]))


def apply_batch(value: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    """
    Centre and scale one variable by the given statistics.

    Args:
        value: The variable.
        stats: The statistics, with the keys ``mean`` and ``std``.

    Returns:
        ``(value - mean) / scale(stats)``.
    """
    return (value - stats["mean"]) / scale(stats)


def undo_batch(value: Tensor, stats: Mapping[str, Tensor]) -> Tensor:
    """
    Invert :func:`apply_batch`.

    Args:
        value: The normalized variable.
        stats: The statistics that ``apply_batch`` used.

    Returns:
        ``value * scale(stats) + mean``.
    """
    return value * scale(stats) + stats["mean"]


def excluded(name: str) -> bool:
    """
    Tell whether a variable is a clock and not a field.

    Args:
        name: The variable name. For a grouped path, the last segment decides.

    Returns:
        True if the name is in ``TIME_KEYS``.
    """
    return name.rsplit("/", 1)[-1] in TIME_KEYS


def blend_running(
    old: Tensor | None, new: Tensor, *, momentum: float = RUNNING_MOMENTUM
) -> Tensor:
    """
    Take one exponential-moving-average step, or the first observation.

    Args:
        old: The running value. ``None`` means that there is no observation yet.
        new: The statistic of the current batch.
        momentum: The weight of ``new`` in the running value.

    Returns:
        A detached copy of ``new`` if ``old`` is ``None``. Otherwise
        ``(1 - momentum) * old + momentum * new``, detached.
    """
    if old is None:
        return new.clone().detach()
    return (1 - momentum) * old + momentum * new.detach()


def running_buffer_names(partition: str, name: str) -> tuple[str, str]:
    """
    Name the buffers that hold the running statistics of a variable.

    The partition is part of the name, because two partitions can hold a variable of the
    same name, and their statistics are not interchangeable.

    Args:
        partition: The partition that holds the variable.
        name: The variable name. A ``/`` becomes ``_``.

    Returns:
        The buffer names of the running mean and of the running standard deviation.
    """
    safe = f"{partition}_{name}".replace("/", "_")
    return f"_bn_running_mean_{safe}", f"_bn_running_std_{safe}"


def stats_from_buffers(
    module: torch.nn.Module, mean: str, std: str
) -> dict[str, Tensor] | None:
    """
    Read the stored statistics of a variable, if the module has learned any.

    Args:
        module: The module that holds the buffers.
        mean: The buffer name of the running mean.
        std: The buffer name of the running standard deviation.

    Returns:
        The ``mean`` and ``std`` tensors, or ``None`` if the module lacks either buffer.
    """
    if not hasattr(module, mean) or not hasattr(module, std):
        return None
    return {"mean": getattr(module, mean), "std": getattr(module, std)}
