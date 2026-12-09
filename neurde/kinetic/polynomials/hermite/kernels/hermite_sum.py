# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sum Hermite coefficients against a velocity-set table: ``sum_k c[..., k] T[k, :]``.

The contraction runs over ``K`` of 6 to 10 against a ``(K, 16)`` table, over every face
of the grid. As a matrix product it is a cutlass GEMM whose 32 x 64 tile is mostly
padding for such shapes. On an RTX 5090 it takes about 190 us at 250 000 rows in fp64,
whatever ``K`` is. That is 1 % of the FP64 peak in flops with the pipe 84 % busy, and 10
ms of an 88 ms double Mach reflection step. The Triton kernel
(:mod:`~neurde.kinetic.polynomials.hermite.kernels.hermite_sum_triton`) does the ``K``
multiply-adds per output element in registers. It takes 45 us at the same size, and it
gives the same numbers to the last bit on the shapes tried.

The sum is a Triton op and not ``K`` multiplies written in torch. Inductor fuses those
into the kernel that makes the coefficients and recomputes them for each of the 16
outputs. On a kernel bound by the fp64 pipe that is slower than the GEMM it replaces:
113 ms a step against 89.

``hermite_sum`` is separate from the kernel file because it keeps the Triton import
optional. On a CPU-only or macOS install it falls back to ``einsum``.
``reconstruct_engine.py`` imports it.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

Tensor = torch.Tensor

cuda_kernel: Callable[[Tensor, Tensor], Tensor] | None
try:
    from .hermite_sum_triton import hermite_sum_cuda as cuda_kernel
except ImportError:  # no Triton: CPU-only and macOS installs use the matrix product
    cuda_kernel = None


def hermite_sum(coeff_stack: Tensor, table: Tensor) -> Tensor:
    """
    Sum Hermite coefficients against a velocity-set table: ``sum_k c[..., k] T[k, :]``.

    The function uses the Triton kernel when it exists, the coefficients are on a CUDA
    device and neither input needs a gradient. Otherwise it uses ``einsum``.

    Args:
        coeff_stack: The coefficients, of shape ``(..., K)``.
        table: The table, of shape ``(K, Q)``.

    Returns:
        The populations, of shape ``(..., Q)``.
    """
    if (
        cuda_kernel is None
        or not coeff_stack.is_cuda
        or coeff_stack.requires_grad
        or table.requires_grad
    ):
        return torch.einsum("...k,kq->...q", coeff_stack, table)
    return cuda_kernel(coeff_stack, table)
