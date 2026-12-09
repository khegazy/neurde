# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""``hermite_sum`` (`neurde/kinetic/polynomials/hermite/kernels/hermite_sum.py`): the
populations of Hermite coefficients on a ``(K, Q)`` table."""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.polynomials.hermite.kernels.hermite_sum import hermite_sum

DTYPES = [torch.float64, torch.float32]
TOLERANCE = {torch.float64: 1e-12, torch.float32: 1e-5}


def reference(coeff_stack: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return (coeff_stack[..., None] * table).sum(dim=-2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DTYPES, ids=("float64", "float32"))
@pytest.mark.parametrize(
    ("k", "q", "leading"),
    [(10, 16, (7,)), (6, 16, (3, 5)), (10, 16, (1,)), (6, 16, (1001,)), (4, 9, (130,))],
    ids=("k10", "k6-2d", "one-row", "rows-not-a-block", "q-not-a-power-of-two"),
)
def test_the_kernel_gives_the_sum_over_the_coefficients(
    k: int, q: int, leading: tuple[int, ...], dtype: torch.dtype
) -> None:
    """Every output is the ``K`` products summed, on a count of rows that is not a
    multiple of the program's block and on a ``Q`` that is not a power of two."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    coeff_stack = torch.randn(
        (*leading, k), generator=generator, device="cuda", dtype=dtype
    )
    table = torch.randn((k, q), generator=generator, device="cuda", dtype=dtype)

    got = hermite_sum(coeff_stack, table)

    assert got.shape == (*leading, q)
    torch.testing.assert_close(
        got, reference(coeff_stack, table), atol=TOLERANCE[dtype], rtol=TOLERANCE[dtype]
    )


@pytest.mark.gpu
def test_a_transposed_view_of_the_coefficients_is_read_as_it_is() -> None:
    """The kernel reads a contiguous copy, not the strides of a view."""
    base = torch.randn(10, 300, device="cuda", dtype=torch.float64)
    table = torch.randn(10, 16, device="cuda", dtype=torch.float64)
    view = base.t()

    torch.testing.assert_close(
        hermite_sum(view, table), reference(view, table), atol=1e-12, rtol=1e-12
    )


@pytest.mark.gpu
def test_the_compiled_sum_feeding_an_add_is_the_eager_one() -> None:
    """Inside ``torch.compile`` the kernel is one launch whose result the caller's add
    reads, and the answer is the eager one."""
    coeff_stack = torch.randn(4097, 10, device="cuda", dtype=torch.float64)
    table = torch.randn(10, 16, device="cuda", dtype=torch.float64)
    out = torch.randn(4097, 16, device="cuda", dtype=torch.float64)

    compiled = torch.compile(lambda c, t, o: o + hermite_sum(c, t))

    torch.testing.assert_close(
        compiled(coeff_stack, table, out),
        out + hermite_sum(coeff_stack, table),
        atol=1e-12,
        rtol=1e-12,
    )


def test_a_cpu_tensor_takes_the_matrix_product() -> None:
    coeff_stack = torch.randn(33, 10, dtype=torch.float64)
    table = torch.randn(10, 16, dtype=torch.float64)

    assert torch.equal(
        hermite_sum(coeff_stack, table),
        torch.einsum("...k,kq->...q", coeff_stack, table),
    )
