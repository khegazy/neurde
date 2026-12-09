# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fourier-space primitives of periodic fields: `neurde/utils/spectral.py`.

The odd grids have no Nyquist mode, where the spectral operators commute exactly, so each
identity holds to rounding on any periodic field.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.utils.spectral import (
    fourier_energy_density,
    largest_shell,
    shell_index,
    shell_spectrum,
    spectral_derivative,
)

N = 7


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_the_derivative_of_a_sine_mode_is_its_wavenumber_times_the_cosine(
    mode: int,
) -> None:
    length = 2.0 * math.pi
    x = torch.arange(N, dtype=torch.float64) * (length / N)
    field = torch.sin(mode * x)[:, None] * torch.ones(1, N, dtype=torch.float64)

    derivative = spectral_derivative(field, 0, spacing=length / N)

    expected = (
        mode * torch.cos(mode * x)[:, None] * torch.ones(1, N, dtype=torch.float64)
    )
    torch.testing.assert_close(derivative, expected, atol=1e-12, rtol=0.0)


def test_each_axis_is_differentiated_on_its_own_spacing() -> None:
    nx, ny = 9, 11
    x = torch.arange(nx, dtype=torch.float64) * (2.0 * math.pi / nx)
    y = torch.arange(ny, dtype=torch.float64) * (4.0 * math.pi / ny)
    field = torch.sin(x)[:, None] * torch.cos(y)[None, :]
    spacing = [2.0 * math.pi / nx, 4.0 * math.pi / ny]

    d_x = spectral_derivative(field, 0, spacing=spacing)
    d_y = spectral_derivative(field, 1, spacing=spacing)

    torch.testing.assert_close(
        d_x, torch.cos(x)[:, None] * torch.cos(y)[None, :], atol=1e-12, rtol=0.0
    )
    torch.testing.assert_close(
        d_y, -torch.sin(x)[:, None] * torch.sin(y)[None, :], atol=1e-12, rtol=0.0
    )


@pytest.mark.parametrize("grid", [(16, 16), (9, 12), (8, 8, 8), (7, 9, 10)])
def test_the_largest_shell_is_the_corner_of_the_box(grid: tuple[int, ...]) -> None:
    assert int(shell_index(grid).max()) == largest_shell(grid)


@pytest.mark.parametrize("grid", [(16, 16), (9, 12), (8, 8, 8)])
def test_the_shells_partition_the_energy(grid: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    field = torch.randn(2, len(grid), 3, *grid, dtype=torch.float64)

    density = fourier_energy_density(field, len(grid))
    spectrum = shell_spectrum(density)

    assert density.shape == (2 * 3, *grid)
    assert spectrum.shape == (2 * 3, largest_shell(grid) + 1)
    kinetic = 0.5 * field.pow(2).sum(dim=1).mean(dim=tuple(range(-len(grid), 0)))
    torch.testing.assert_close(spectrum.sum(dim=1), kinetic.reshape(-1))


def test_a_single_mode_lies_in_the_shell_of_its_wavenumber() -> None:
    n = 16
    i = torch.arange(n, dtype=torch.float64)
    phase = 2.0 * math.pi * (3 * i[:, None] + 4 * i[None, :]) / n
    field = torch.cos(phase)[None, None]

    spectrum = shell_spectrum(fourier_energy_density(field, 2))[0]

    assert int(spectrum.argmax()) == 5  # |(3, 4)| = 5
    assert spectrum[5].item() == pytest.approx(0.25)
    assert spectrum.sum().item() == pytest.approx(0.25)


def test_there_are_at_least_the_shells_asked_for_and_they_are_empty() -> None:
    density = fourier_energy_density(torch.randn(1, 2, 8, 8), 2)

    spectrum = shell_spectrum(density, minlength=20)

    assert spectrum.shape == (1, 20)
    assert torch.all(spectrum[:, largest_shell((8, 8)) + 1 :] == 0.0)


def test_the_shell_energy_has_a_gradient() -> None:
    field = torch.randn(1, 2, 8, 8, dtype=torch.float64, requires_grad=True)

    shell_spectrum(fourier_energy_density(field, 2))[:, 1:4].sum().backward()

    assert field.grad is not None and torch.isfinite(field.grad).all()
    assert field.grad.abs().max() > 0.0
