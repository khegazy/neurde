# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The floored scalar Newton step (`neurde.utils.newton.direction`) the entropic solver
uses."""

from __future__ import annotations

import pytest
import torch
from neurde.utils.newton.direction import scalar_newton_direction


@pytest.mark.parametrize(
    ("fallback_sign", "expected"),
    [
        pytest.param(None, [0.5, 1e6, -1e6, 1e6], id="derivative-sign-kept"),
        pytest.param(-1.0, [0.5, -1e6, -1e6, -1e6], id="fixed-negative-sign"),
    ],
)
def test_scalar_newton_direction_floors_the_derivative_with_a_sign(
    fallback_sign: float | None, expected: list[float]
) -> None:
    """Below the floor the step is ``residual / (sign * floor)``: the derivative's own
    sign by default, or the stated fallback sign."""
    residual = torch.ones(4, dtype=torch.float64)
    derivative = torch.tensor([2.0, 0.0, -1e-20, 1e-20], dtype=torch.float64)

    direction, fallback = scalar_newton_direction(
        residual,
        derivative,
        derivative_floor=1e-6,
        **({} if fallback_sign is None else {"fallback_sign": fallback_sign}),
    )

    torch.testing.assert_close(direction, torch.tensor(expected, dtype=torch.float64))
    assert torch.equal(fallback, torch.tensor([False, True, True, True]))


def test_scalar_newton_direction_uses_explicit_machine_eps_floor() -> None:
    residual = torch.ones(2, dtype=torch.float32)
    eps = torch.finfo(torch.float32).eps
    derivative = torch.full((2,), 0.5 * eps, dtype=torch.float32)
    _, fallback = scalar_newton_direction(residual, derivative, derivative_floor=eps)
    assert bool(fallback.all().item())
