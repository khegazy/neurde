# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Error norms of a field against a reference.

``linf_error`` and ``relative_l1_error`` take an optional ``vector_dim`` for a vector
field. The error at a cell is then the Euclidean norm over that axis.
``relative_l2_error`` takes whole fields and no ``vector_dim``. The norms score a
verification against an exact or a fine-grid solution.

Code outside the package imports them: ``simulations/ibm/reference.py``,
``scripts/finite_volume_probes/run_case.py`` and ``forecast_table``. ``relative_l2_error`` is in
``PUBLIC_API``. The file stays apart from ``metrics.pointwise``, whose ``relative_l2``
is a batched loss kernel.
"""

from __future__ import annotations

import torch
from torch import Tensor

from neurde.utils.tensor import dtype_eps


def _magnitude(value: Tensor, vector_dim: int | None) -> Tensor:
    return value.abs() if vector_dim is None else value.norm(dim=vector_dim)


def linf_error(
    pred: Tensor, target: Tensor, *, vector_dim: int | None = None
) -> Tensor:
    """
    Return the largest error of any cell, the Chebyshev norm.

    Args:
        pred: The field to score.
        target: The reference field, the same shape as ``pred``.
        vector_dim: The axis of the vector components. The error at a cell is the
            Euclidean norm over it. ``None`` takes the absolute error of each element.

    Returns:
        The largest error, a scalar tensor.
    """
    return _magnitude(pred - target, vector_dim).max()


def relative_l1_error(
    pred: Tensor, target: Tensor, *, vector_dim: int | None = None
) -> Tensor:
    """
    Return the mean error over the mean magnitude of the reference.

    The denominator carries the machine epsilon of the error dtype, which guards a zero
    reference.

    Args:
        pred: The field to score.
        target: The reference field, the same shape as ``pred``.
        vector_dim: The axis of the vector components. The error and the magnitude at a
            cell are Euclidean norms over it. ``None`` takes the absolute value of each
            element.

    Returns:
        The relative error, a scalar tensor.
    """
    error = _magnitude(pred - target, vector_dim).mean()
    return error / (_magnitude(target, vector_dim).mean() + dtype_eps(error))


def relative_l2_error(pred: Tensor, target: Tensor) -> Tensor:
    """
    Return ``||pred - target|| / ||target||`` over the whole field.

    The denominator carries the machine epsilon of the error dtype, which guards a zero
    reference.

    Args:
        pred: The field to score.
        target: The reference field, the same shape as ``pred``.

    Returns:
        The relative error, a scalar tensor.

    Examples:
        >>> import torch
        >>> from neurde.api.evaluation import relative_l2_error
        >>> target = torch.tensor([3.0, 4.0])
        >>> round(relative_l2_error(torch.tensor([3.0, 4.5]), target).item(), 6)
        0.1
        >>> relative_l2_error(target, target).item()
        0.0
    """
    error = torch.norm(pred - target)
    return error / (torch.norm(target) + dtype_eps(error))
