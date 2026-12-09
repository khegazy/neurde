# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Regularized delta kernels for continuum IBM (neurde/ibm/delta.py)."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from neurde.ibm.delta import (
    DELTA_KERNELS,
    PESKIN_3,
    PESKIN_4,
    YANG_PESKIN_4,
    DeltaKernel,
    get_delta_kernel,
    yang_cosine_phi,
)
from tests.support import strategies as st_k

KERNELS = [pytest.param(kernel, id=name) for name, kernel in DELTA_KERNELS.items()]
OFFSETS = st_k.finite_floats(0.0, 1.0)


def _weights(kernel: DeltaKernel, offset: float) -> torch.Tensor:
    """The kernel's stencil weights ``phi(x - j)`` at sub-cell position *offset*."""
    x = torch.tensor(offset, dtype=torch.float64)
    base = math.ceil(offset - kernel.support)
    return torch.stack(
        [kernel.phi(x - (base + k)) for k in range(kernel.stencil_width)]
    )


@pytest.mark.property
@pytest.mark.parametrize("kernel", KERNELS)
@given(offset=OFFSETS)
@settings(max_examples=30)
def test_delta_phi_partition_of_unity(kernel: DeltaKernel, offset: float) -> None:
    """The stencil weights sum to one wherever in the cell the marker sits."""
    total = _weights(kernel, offset).sum()

    torch.testing.assert_close(
        total, torch.tensor(1.0, dtype=torch.float64), rtol=0.0, atol=1e-12
    )


@pytest.mark.property
@pytest.mark.parametrize("kernel", KERNELS)
@given(offset=OFFSETS)
@settings(max_examples=30)
def test_kernel_squared_sum_is_c_s(kernel: DeltaKernel, offset: float) -> None:
    """``sum phi^2 = C_s``: constant for the Peskin and cosine kernels, within a bounded
    drift of its tabulated value for the Yang-smoothed ones."""
    squared = float((_weights(kernel, offset) ** 2).sum())

    tolerance = 0.05 if kernel.name.startswith("yang_") else 1e-12
    assert abs(squared - kernel.C_s) < tolerance


@pytest.mark.parametrize(
    ("kernel", "c_s"),
    [(PESKIN_4, 0.375), (PESKIN_3, 0.5)],
    ids=["peskin_4", "peskin_3"],
)
def test_optimal_acceleration_is_the_reciprocal_of_c_s(
    kernel: DeltaKernel, c_s: float
) -> None:
    """Peskin's identities [@Suzuki2025]: ``omega_opt = 1 / C_s``."""
    assert kernel.C_s == pytest.approx(c_s, abs=1e-15)
    assert kernel.omega_opt == pytest.approx(1.0 / c_s, abs=1e-14)


def test_yang_cosine_matches_parent_integral() -> None:
    """
    Closed-form ``yang_cosine`` matches the integral of its parent cosine.

    This is [@Yang2009, Eq. 13].
    """

    def parent_cosine(x: float) -> float:
        a = abs(x)
        return 0.0 if a >= 2.0 else 0.25 * (1.0 + math.cos(math.pi * a / 2.0))

    for x in torch.linspace(-2.4, 2.4, 49, dtype=torch.float64):
        xs = torch.linspace(float(x) - 0.5, float(x) + 0.5, 65, dtype=torch.float64)
        ys = torch.tensor([parent_cosine(float(t)) for t in xs], dtype=torch.float64)
        quad = float(torch.trapezoid(ys, xs))
        assert abs(float(yang_cosine_phi(x)) - quad) < 2e-4


def _second_moment_of_derivative(kernel: DeltaKernel, r: float) -> float:
    """``sum_j (r - j)^2 phi'(r - j)``, by a central difference."""
    eps = 1e-6
    base = math.ceil(r - kernel.support)
    total = 0.0
    for j in range(kernel.stencil_width):
        x = r - (base + j)
        derivative = (
            float(kernel.phi(torch.tensor(x + eps, dtype=torch.float64)))
            - float(kernel.phi(torch.tensor(x - eps, dtype=torch.float64)))
        ) / (2.0 * eps)
        total += x * x * derivative
    return total


@pytest.mark.property
@given(r=st_k.finite_floats(0.0, 0.75))
@settings(max_examples=30)
def test_yang_smoothed_derivative_second_moment(r: float) -> None:
    """
    Derivatives of the smoothed kernel satisfy the second discrete moment [@Yang2009].

    The moment is ``sum (r-j)^2 phi'(r-j) ~ 0``, which the parent does not in general.
    """
    parent = abs(_second_moment_of_derivative(PESKIN_4, r))
    smoothed = abs(_second_moment_of_derivative(YANG_PESKIN_4, r))

    assert smoothed < 0.05 * max(parent, 1e-3)


def test_get_delta_kernel_unknown() -> None:
    with pytest.raises(ValueError, match="unsupported ibm.delta"):
        get_delta_kernel("roma_6")
