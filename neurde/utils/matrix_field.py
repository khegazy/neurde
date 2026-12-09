# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Pointwise algebra of a matrix field: trace, deviatoric part and norm.

The calculators, the eddy-viscosity subgrid model and the LBM subgrid stress share these
functions. They use no neighbouring cells, so they sit in the lowest layer.

A matrix field ``(B, D, D, *spatial)`` is a ``D x D`` matrix in every cell, with the two
matrix axes after the batch. Each function returns a field in the layout of every other
(``(B, C, *spatial)``). So a trace or a norm is the one channel it is, and it goes where
a scalar field goes.
"""

from __future__ import annotations

import torch

type Tensor = torch.Tensor


def trace(matrix: Tensor) -> Tensor:
    """
    Return the trace of a matrix field.

    Args:
        matrix: A matrix field, shape ``(B, D, D, *spatial)``.

    Returns:
        ``tr(M)`` in every cell, shape ``(B, 1, *spatial)``.
    """
    return torch.diagonal(matrix, dim1=1, dim2=2).sum(dim=-1).unsqueeze(1)


def deviatoric(matrix: Tensor) -> Tensor:
    """
    Return the deviatoric part of a matrix field.

    The part is ``M - tr(M) I / D``, the matrix without its trace. The input stays as it
    was.

    Args:
        matrix: A matrix field, shape ``(B, D, D, *spatial)``.

    Returns:
        A new tensor, shape ``(B, D, D, *spatial)``.
    """
    dimension = matrix.shape[1]
    unit = torch.eye(dimension, dtype=matrix.dtype, device=matrix.device)
    unit = unit.view(1, dimension, dimension, *([1] * (matrix.ndim - 3)))
    return matrix - trace(matrix).unsqueeze(1) / dimension * unit


def frobenius_norm(matrix: Tensor) -> Tensor:
    """
    Return the Frobenius norm of a matrix field.

    Args:
        matrix: A matrix field, shape ``(B, D, D, *spatial)``.

    Returns:
        ``sqrt(M_ij M_ij)`` in every cell, shape ``(B, 1, *spatial)``.
    """
    return torch.linalg.vector_norm(matrix, dim=(1, 2)).unsqueeze(1)
