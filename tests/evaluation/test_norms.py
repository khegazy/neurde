# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/evaluation/norms.py`: the error of a field against its reference."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.evaluation.norms import linf_error, relative_l1_error, relative_l2_error
from tests.support import strategies as st_k


def test_the_norms_of_a_known_error() -> None:
    pred = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    target = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)

    assert linf_error(pred, target).item() == pytest.approx(2.0)
    assert relative_l1_error(pred, target).item() == pytest.approx(1.0)
    assert relative_l2_error(pred, target).item() == pytest.approx(5**0.5 / 3**0.5)


def test_the_error_of_a_vector_field_is_the_euclidean_norm_over_its_components() -> (
    None
):
    target = torch.tensor([[3.0, 4.0], [0.0, 5.0]], dtype=torch.float64)
    pred = target + torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=torch.float64)

    assert linf_error(pred, target, vector_dim=-1).item() == pytest.approx(2.0)
    assert relative_l1_error(pred, target, vector_dim=-1).item() == pytest.approx(
        1.5 / 5.0
    )


@pytest.mark.property
@given(field=st_k.signed_tensor((3, 5), bound=10.0))
def test_a_field_is_at_zero_distance_from_itself(field: torch.Tensor) -> None:
    for norm in (linf_error, relative_l1_error, relative_l2_error):
        assert norm(field, field).item() == 0.0


@pytest.mark.property
@given(fields=st_k.norm_tensors())
def test_the_max_error_is_a_metric(
    fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Symmetric and obeying the triangle inequality."""
    a, b, c = fields

    assert linf_error(a, b).item() == linf_error(b, a).item()
    assert linf_error(a, c).item() <= (
        linf_error(a, b).item() + linf_error(b, c).item() + 1e-9
    )


@pytest.mark.property
@given(fields=st_k.norm_tensors(), scale=st_k.finite_floats(0.1, 10.0))
def test_a_relative_error_does_not_depend_on_the_units_of_the_field(
    fields: tuple[torch.Tensor, torch.Tensor, torch.Tensor], scale: float
) -> None:
    """Both terms of the ratio scale with the field, which is why the scores of a
    verification are comparable between fields."""
    a, b, _ = fields
    b = b.abs() + 1.0  # a reference away from zero: its guard is not scaled
    for norm in (relative_l1_error, relative_l2_error):
        assert norm(scale * a, scale * b).item() == pytest.approx(
            norm(a, b).item(), rel=1e-6, abs=1e-9
        )
