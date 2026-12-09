# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Triton kernel and torch op that compute the Hermite sum on CUDA.

The kernel is the one behind
:func:`~neurde.kinetic.polynomials.hermite.kernels.hermite_sum.hermite_sum`, which
imports this file. It is a separate file because ``import triton`` fails on CPU-only and
macOS installs. ``hermite_sum.py`` catches that failure, and ``ty.toml`` excludes this
file for the same reason.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

Tensor = torch.Tensor

ROWS_PER_PROGRAM = 128


@triton.jit
def hermite_sum_kernel(
    coeff_ptr: tl.tensor,
    table_ptr: tl.tensor,
    out_ptr: tl.tensor,
    n: int,
    K: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    ROWS: tl.constexpr,
) -> None:
    """
    Compute one block of rows of the Hermite sum in registers.

    One program handles ``ROWS`` rows. For each ``k`` it multiplies the column of
    coefficients by a row of the table and adds the product to the output block.

    Args:
        coeff_ptr: The coefficients, ``n`` rows of ``K`` values, contiguous.
        table_ptr: The table, ``K`` rows of ``Q`` values, contiguous.
        out_ptr: The output, ``n`` rows of ``Q`` values, contiguous.
        n: The number of rows.
        K: The number of coefficients in a row.
        Q: The number of values in a row of the table and of the output.
        Q_PAD: ``Q`` padded to a power of two.
        ROWS: The number of rows that one program handles.
    """
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    q = tl.arange(0, Q_PAD)
    row_ok = rows < n
    q_ok = q < Q
    acc = tl.zeros((ROWS, Q_PAD), dtype=out_ptr.dtype.element_ty)  # ty: ignore[invalid-argument-type]
    for k in tl.static_range(K):
        c = tl.load(coeff_ptr + rows * K + k, mask=row_ok, other=0.0)
        t = tl.load(table_ptr + k * Q + q, mask=q_ok, other=0.0)
        acc += c[:, None] * t[None, :]
    tl.store(
        out_ptr + rows[:, None] * Q + q[None, :],
        acc,
        mask=row_ok[:, None] & q_ok[None, :],
    )


@triton_op("neurde::hermite_sum", mutates_args={})
def hermite_sum_cuda(coeff_stack: Tensor, table: Tensor) -> Tensor:
    """
    Compute the Hermite sum on CUDA with the Triton kernel.

    The op is ``neurde::hermite_sum``.

    Args:
        coeff_stack: The coefficients, of shape ``(..., K)``.
        table: The table, of shape ``(K, Q)``.

    Returns:
        The populations, of shape ``(..., Q)``.
    """
    k, q = table.shape
    flat = coeff_stack.reshape(-1, k).contiguous()
    n = flat.shape[0]
    out = torch.empty((n, q), dtype=flat.dtype, device=flat.device)
    wrap_triton(hermite_sum_kernel)[(triton.cdiv(n, ROWS_PER_PROGRAM),)](  # ty: ignore[invalid-argument-type]
        flat,
        table.contiguous(),
        out,
        n,
        K=k,
        Q=q,
        Q_PAD=triton.next_power_of_2(q),  # ty: ignore[invalid-argument-type]
        ROWS=ROWS_PER_PROGRAM,
        num_warps=4,
    )
    return out.reshape(*coeff_stack.shape[:-1], q)
