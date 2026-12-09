# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/context/numeric.py`: the device / precision pair and the floors that
follow."""

from __future__ import annotations

import pytest
import torch
from neurde.context.numeric import Numeric
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.tensor import dtype_tiny
from tests.support import solver_for


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_floor_is_the_smallest_normal_number_of_the_precision(
    dtype: torch.dtype,
) -> None:
    numeric = Numeric(dtype=dtype, device=torch.device("cpu"))
    assert numeric.floor == dtype_tiny(dtype)


def test_a_solvers_floor_is_the_tiny_of_its_float64_run() -> None:
    """The solvers a case builds take their positivity floor from the run's
    precision."""
    solver = kinetic_solver_of(solver_for("testing/finite_volume_2d_uniform"))
    assert solver.numeric.dtype is torch.float64
    assert solver.numeric.floor == dtype_tiny(torch.float64)


F32 = Numeric(dtype=torch.float32, device=torch.device("cpu"))


def test_tensor_takes_a_scalar_a_sequence_or_a_tensor_in_the_runs_precision() -> None:
    from_scalar = F32.tensor(2)
    from_sequence = F32.tensor([1.0, 2.0])
    from_tensor = F32.tensor(torch.tensor([1.0, 2.0], dtype=torch.float64))

    assert from_scalar.dtype is torch.float32 and from_scalar.shape == ()
    assert from_sequence.dtype is torch.float32 and from_sequence.shape == (2,)
    assert from_tensor.dtype is torch.float32 and from_tensor.shape == (2,)


def test_optional_leaves_an_absent_value_absent() -> None:
    assert F32.optional(None) is None
    assert F32.optional(1.5) == F32.tensor(1.5)


def test_the_constructors_are_of_the_runs_precision_and_shape() -> None:
    zeros, ones = F32.zeros((2, 3)), F32.ones((4,))
    full, steps = F32.full((2, 2), 1.5), F32.arange(1, 4)

    assert (zeros.dtype, ones.dtype, full.dtype, steps.dtype) == (torch.float32,) * 4
    assert zeros.shape == (2, 3) and not zeros.any()
    assert ones.shape == (4,) and bool((ones == 1).all())
    assert bool((full == 1.5).all())
    assert steps.tolist() == [1.0, 2.0, 3.0]


def test_eps_is_the_roundoff_of_the_precision() -> None:
    assert F32.eps == torch.finfo(torch.float32).eps


def test_the_clamps_keep_a_value_positive_or_off_zero_by_the_precisions_guards() -> (
    None
):
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)

    assert F32.clamp_floor(x).tolist() == [F32.floor, F32.floor, 1.0]
    assert F32.clamp_eps(x).tolist() == [F32.eps, F32.eps, 1.0]
