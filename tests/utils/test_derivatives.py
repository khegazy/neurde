# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spectral and finite-difference derivatives: `neurde/utils/derivatives.py`.

A field that is not periodic along an axis is differenced there; the controls pin what a
Fourier derivative does to such a field, which is the reason the axis is named.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from neurde.utils.derivatives import derivative, divergence, vorticity
from neurde.utils.spectral import spectral_derivative
from tests.support import strategies as st_k

N = 7
TWO_PI = 2.0 * math.pi


def ramp(n: int, dx: float) -> torch.Tensor:
    return torch.arange(n, dtype=torch.float64) * dx


@pytest.mark.property
@settings(max_examples=30)
@given(phi=st_k.signed_tensor((N, N), bound=1.0))
def test_a_gradient_field_has_no_vorticity(phi: torch.Tensor) -> None:
    velocity = torch.stack([spectral_derivative(phi, 0), spectral_derivative(phi, 1)])

    assert vorticity(velocity).abs().max() < 1e-8


@pytest.mark.property
@settings(max_examples=30)
@given(psi=st_k.signed_tensor((N, N), bound=1.0))
def test_a_stream_function_velocity_is_divergence_free(psi: torch.Tensor) -> None:
    velocity = torch.stack([spectral_derivative(psi, 1), -spectral_derivative(psi, 0)])

    assert divergence(velocity).abs().max() < 1e-8


def test_the_vorticity_of_a_shear_flow_is_its_gradient_in_two_and_three_dimensions() -> (
    None
):
    x = ramp(N, TWO_PI / N)
    shear = torch.sin(x)

    flow_2d = torch.zeros(2, N, N, dtype=torch.float64)
    flow_2d[1] = shear[:, None]
    omega_2d = vorticity(flow_2d, spacing=TWO_PI / N)
    torch.testing.assert_close(
        omega_2d, torch.cos(x)[:, None] * torch.ones(1, N, dtype=torch.float64)
    )

    flow_3d = torch.zeros(3, N, N, N, dtype=torch.float64)
    flow_3d[2] = shear[:, None, None]
    omega_3d = vorticity(flow_3d, spacing=TWO_PI / N)
    assert omega_3d.shape == (3, N, N, N)
    torch.testing.assert_close(
        omega_3d[1],
        -torch.cos(x)[:, None, None] * torch.ones(1, N, N, dtype=torch.float64),
    )
    assert omega_3d[0].abs().max() < 1e-12 and omega_3d[2].abs().max() < 1e-12

    with pytest.raises(ValueError, match="2D/3D"):
        vorticity(torch.zeros(4, N, N, N, N))


def test_an_axis_is_spectral_unless_it_is_named_non_periodic() -> None:
    field = torch.randn(9, 9, dtype=torch.float64)

    torch.testing.assert_close(
        derivative(field, 1, spacing=0.5), spectral_derivative(field, 1, spacing=0.5)
    )
    torch.testing.assert_close(
        derivative(field, 1, spacing=0.5, non_periodic_axes=(0,)),
        spectral_derivative(field, 1, spacing=0.5),
    )


def test_a_ramp_is_differenced_exactly_where_a_fourier_derivative_rings() -> None:
    n, dx = 32, 0.25
    field = (ramp(n, dx) * 3.0)[:, None] * torch.ones(1, n, dtype=torch.float64)

    differenced = derivative(field, 0, spacing=dx, non_periodic_axes=(0,))
    fourier = derivative(field, 0, spacing=dx)

    torch.testing.assert_close(differenced, torch.full_like(field, 3.0))
    assert (fourier - 3.0).abs().max() > 1.0


def test_a_finite_difference_is_second_order_inside_and_first_order_in_the_end_cells() -> (
    None
):
    def errors(n: int) -> tuple[float, float]:
        dx = 1.0 / (n - 1)
        x = ramp(n, dx)
        exact = torch.cos(x)
        found = derivative(torch.sin(x), 0, spacing=dx, non_periodic_axes=(0,))
        return (
            (found - exact)[1:-1].abs().max().item(),
            (found - exact)[[0, -1]].abs().max().item(),
        )

    coarse_inner, coarse_end = errors(33)
    fine_inner, fine_end = errors(65)

    assert coarse_inner / fine_inner == pytest.approx(4.0, rel=0.1)
    assert coarse_end / fine_end == pytest.approx(2.0, rel=0.1)


def test_the_end_cells_use_the_one_sided_difference() -> None:
    field = torch.tensor([1.0, 4.0, 9.0, 16.0], dtype=torch.float64)

    found = derivative(field, 0, spacing=0.5, non_periodic_axes=(0,))

    torch.testing.assert_close(
        found,
        torch.tensor([6.0, 8.0, 12.0, 14.0], dtype=torch.float64),
    )


def test_only_the_named_axes_are_differenced_and_each_on_its_own_spacing() -> None:
    nx, ny = 16, 21
    dx, dy = TWO_PI / nx, 0.1
    x, y = ramp(nx, dx), ramp(ny, dy)
    field = torch.sin(x)[:, None] * (2.0 * y)[None, :]

    d_x = derivative(field, 0, spacing=[dx, dy], non_periodic_axes=(1,))
    d_y = derivative(field, 1, spacing=[dx, dy], non_periodic_axes=(1,))

    torch.testing.assert_close(
        d_x, torch.cos(x)[:, None] * (2.0 * y)[None, :], atol=1e-12, rtol=0.0
    )
    torch.testing.assert_close(
        d_y, torch.sin(x)[:, None] * torch.full((1, ny), 2.0, dtype=torch.float64)
    )


def test_a_solid_body_rotation_has_uniform_vorticity_to_the_walls() -> None:
    n = 12
    x, y = torch.meshgrid(ramp(n, 0.5), ramp(n, 0.5), indexing="ij")
    rotation = torch.stack([-y, x])

    omega = vorticity(rotation, spacing=0.5, non_periodic_axes=(0, 1))

    torch.testing.assert_close(omega, torch.full((n, n), 2.0, dtype=torch.float64))
    assert (vorticity(rotation, spacing=0.5) - 2.0).abs().max() > 1.0


def test_a_three_dimensional_curl_is_differenced_on_every_named_axis() -> None:
    n = 6
    x, y, z = torch.meshgrid(*[ramp(n, 1.0)] * 3, indexing="ij")
    velocity = torch.stack([torch.zeros_like(x), torch.zeros_like(x), x * y])

    curl = vorticity(velocity, non_periodic_axes=(0, 1, 2))

    torch.testing.assert_close(curl, torch.stack([x, -y, torch.zeros_like(z)]))
    assert divergence(velocity, non_periodic_axes=(0, 1, 2)).abs().max() < 1e-12
