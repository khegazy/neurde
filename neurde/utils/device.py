# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Device and dtype resolution, and seeding of the NumPy and torch generators.

The file resolves a device name to a normalized torch device and a dtype name to a torch
dtype. It is separate because config, context, runtime and training all resolve devices
and dtypes before any ``Numeric`` exists. ``set_seed`` has one caller,
``neurde.runtime.launch``.
"""

from __future__ import annotations

import numpy as np
import torch

# Launch / YAML shorthands that are not ``torch`` attribute names.
_TORCH_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def set_seed(seed: int = 0) -> None:
    """
    Seed the torch, NumPy and CUDA random generators.

    The function does not seed Python's ``random`` module.

    Args:
        seed: The seed for every generator. Default 0.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_device(device: str | torch.device | None = None) -> torch.device:
    """
    Return a normalized ``torch.device``.

    A CPU device always becomes ``torch.device("cpu")``. ``cpu`` and ``cpu:0`` name the
    same hardware, but PyTorch stores them as distinct device objects. Mixing them
    breaks ``torch.compile`` (Dynamo fake tensors) even when eager ``mul`` appears to
    work.

    Args:
        device: A device name or object. ``None`` selects ``cuda`` when it is available
            and ``cpu`` otherwise.

    Returns:
        The device.
    """
    if device is not None:
        d = torch.device(device)
        if d.type == "cpu":
            return torch.device("cpu")
        return d
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dtype(
    value: str | torch.dtype | torch.Tensor | None,
    *,
    default: torch.dtype | None = None,
) -> torch.dtype:
    """
    Resolve a dtype name, a dtype or a tensor to a ``torch.dtype``.

    The function accepts physics names (``float64``, ``torch.float64``), AMP shorthands
    (``bf16``, ``fp16``) and full torch names (``bfloat16``, ``float16``). A name is
    stripped and lowercased first.

    Args:
        value: A dtype name, a ``torch.dtype``, or a tensor whose dtype the function
            returns.
        default: The result when *value* is ``None``.

    Returns:
        The resolved dtype.

    Raises:
        ValueError: If *value* is ``None`` and there is no *default*, or if a name is
            not a torch dtype.
    """
    if value is None:
        if default is not None:
            return default
        raise ValueError("dtype is required")
    if isinstance(value, torch.Tensor):
        return value.dtype
    if isinstance(value, torch.dtype):
        return value
    key = value.strip().lower().removeprefix("torch.")
    alias = _TORCH_DTYPE_ALIASES.get(key)
    if alias is not None:
        return alias
    if hasattr(torch, key):
        resolved = getattr(torch, key)
        if isinstance(resolved, torch.dtype):
            return resolved
    raise ValueError(f"unknown torch dtype {value!r}")
