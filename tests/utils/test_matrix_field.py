# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The pointwise algebra of a matrix field ``(B, D, D, *spatial)``."""

from __future__ import annotations

import pytest
import torch
from neurde.utils.matrix_field import deviatoric, frobenius_norm, trace


@pytest.fixture
def matrices() -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    return torch.randn(2, 3, 3, 4, 5, dtype=torch.float64, generator=generator)


def test_the_trace_is_a_one_channel_field_of_the_diagonal_sum(
    matrices: torch.Tensor,
) -> None:
    expected = matrices[:, 0, 0] + matrices[:, 1, 1] + matrices[:, 2, 2]

    got = trace(matrices)

    assert got.shape == (2, 1, 4, 5)
    torch.testing.assert_close(got[:, 0], expected)


def test_the_deviatoric_part_has_no_trace_and_leaves_its_argument_as_it_was(
    matrices: torch.Tensor,
) -> None:
    before = matrices.clone()

    got = deviatoric(matrices)

    assert got.shape == matrices.shape
    assert float(trace(got).abs().max()) < 1e-14
    assert torch.equal(matrices, before)


def test_the_deviatoric_part_removes_a_third_of_the_trace_from_each_diagonal_entry(
    matrices: torch.Tensor,
) -> None:
    got = deviatoric(matrices)

    torch.testing.assert_close(
        got[:, 1, 1], matrices[:, 1, 1] - trace(matrices)[:, 0] / 3
    )
    torch.testing.assert_close(got[:, 0, 2], matrices[:, 0, 2])


def test_the_frobenius_norm_is_the_root_of_the_sum_of_squared_entries(
    matrices: torch.Tensor,
) -> None:
    expected = matrices.pow(2).sum(dim=(1, 2)).sqrt()

    got = frobenius_norm(matrices)

    assert got.shape == (2, 1, 4, 5)
    torch.testing.assert_close(got[:, 0], expected)
