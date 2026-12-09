# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coerce a Python, NumPy or torch scalar to a plain Python number.

The coercions are a separate file because they depend only on NumPy and torch. Callers
log or compare run quantities that arrive as tensors or arrays.
"""

from __future__ import annotations

import numpy as np
import torch


def as_float(value: float | np.generic | np.ndarray | torch.Tensor) -> float:
    """
    Convert a Python, NumPy or torch scalar to ``float``.

    Args:
        value: A Python float, a NumPy scalar or size-1 array, or a one-element tensor.
            A tensor with more elements raises the torch error.

    Returns:
        The value as a float.

    Raises:
        ValueError: If *value* is a NumPy array with more than one element.
    """
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(
                f"as_float expects a size-1 array; got shape {value.shape}"
            )
        return float(value.reshape(-1)[0])
    if isinstance(value, np.generic):
        return float(value.item())
    return float(value)


def as_int(value: int | torch.Tensor) -> int:
    """
    Coerce a Python int or a scalar tensor to ``int``.

    A tensor must hold exactly one element.

    Args:
        value: A Python int or a one-element tensor.

    Returns:
        The value as an int.
    """
    if isinstance(value, torch.Tensor):
        return int(value.detach().item())
    return int(value)


def as_float_or_none(value: object) -> float | None:
    """
    Convert a scalar to ``float`` and return ``None`` for anything else.

    The function returns ``None`` for a missing value and for a tensor or array with
    more than one element. It also returns ``None`` for an object that is not a number.
    Otherwise it acts like :func:`as_float`.

    Args:
        value: Any object.

    Returns:
        The value as a float, or ``None``.
    """
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        return float(value.reshape(-1)[0])
    if isinstance(value, np.generic):
        return float(value.item())
    if isinstance(value, (int, float)):
        return float(value)
    return None
