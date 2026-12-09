# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fourier-space primitives of periodic fields.

The file holds wavenumbers, spectral derivatives and shells. The periodic diagnostics,
the spectrum metric and :mod:`neurde.utils.derivatives` import it. It imports only torch,
so every layer can use it.

Every function is a torch kernel on the dtype and device of the tensor it receives. A
field on a GPU is transformed there, and a loss term differentiates through the shell
energies. A *grid* is the tuple of the sizes of the spatial axes. A field is ``(*grid)``
and a vector field ``(D, *grid)``. The batched layouts say so where they are taken.

The conventions follow [@Pope2000, Ch. 6]. With the unnormalized FFT,
``u_hat(m) = sum_x u(x) exp(-2 pi i m . x / N)``, Parseval's identity gives
``0.5 <u_i u_i> = sum_m 0.5 |u_hat_i(m)|^2 / V^2`` with ``V = prod(grid)``. The *shell*
``n`` of an integer mode ``m`` is ``round(|m|)``. The shell energy is that density
summed over the modes of the shell, so the shells partition the energy. The spectral
derivative along axis ``j`` is ``d_j f = ifft(i k_j f_hat)`` with
``k_j = 2 pi fftfreq(N_j, d=dx_j)``.

References:
    - [@Pope2000, Ch. 6]: The spectrum conventions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

Tensor = torch.Tensor


def axis_spacings(
    grid: tuple[int, ...], spacing: float | Iterable[float]
) -> list[float]:
    """
    Return the grid spacing of each axis.

    Args:
        grid: The sizes of the spatial axes.
        spacing: One spacing for all axes, or one spacing for each axis.

    Returns:
        The spacing of each axis, as floats.

    Raises:
        ValueError: If *spacing* is a sequence whose length differs from the number of
            axes.
    """
    if isinstance(spacing, (int, float)):
        return [float(spacing)] * len(grid)
    values = [float(dx) for dx in spacing]
    if len(values) != len(grid):
        raise ValueError(f"spacing has length {len(values)}, expected {len(grid)}")
    return values


def integer_wavenumbers(
    grid: tuple[int, ...], *, device: torch.device | None = None
) -> list[Tensor]:
    """
    Return the integer mode number of every point of the transform of a grid.

    The result is one ``(*grid)`` float64 tensor for each axis, in FFT order
    ``[0, 1, ..., N/2 - 1, -N/2, ..., -1]``. Multiply by ``2 pi / L`` for the physical
    wavenumber on an isotropic periodic domain of side ``L``.

    Args:
        grid: The sizes of the spatial axes.
        device: The device of the tensors. ``None`` is the torch default device.

    Returns:
        A list with one mode-number tensor for each axis.
    """
    axes = [
        torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64, device=device)
        for n in grid
    ]
    return list(torch.meshgrid(*axes, indexing="ij"))


def shell_index(grid: tuple[int, ...], *, device: torch.device | None = None) -> Tensor:
    """
    Return the shell ``round(|m|)`` of every mode of a grid.

    Args:
        grid: The sizes of the spatial axes.
        device: The device of the tensor. ``None`` is the torch default device.

    Returns:
        The shell of each mode, shape ``(*grid)``, dtype int64.
    """
    modes = torch.stack(integer_wavenumbers(grid, device=device))
    return torch.round(torch.sqrt(modes.square().sum(dim=0))).long()


def largest_shell(grid: tuple[int, ...]) -> int:
    """
    Return the highest shell that has a mode on a grid.

    It is the shell of the corner of the box.

    Args:
        grid: The sizes of the spatial axes.

    Returns:
        The highest shell.
    """
    return round(math.sqrt(sum((n // 2) ** 2 for n in grid)))


def fourier_energy_density(field: Tensor, n_spatial: int) -> Tensor:
    """
    Return the Parseval-normalized energy of a field in each Fourier mode.

    *field* has its component axis at 1 and its ``n_spatial`` spatial axes last, such as
    ``(B, C, T, *grid)``. Every other axis flattens into the leading ``N``, and the
    components sum. The density sums over the modes to ``0.5 <field_i field_i>``.

    Args:
        field: The field, with the component axis at 1 and the spatial axes last.
        n_spatial: The number of spatial axes.

    Returns:
        The energy density, shape ``(N, *grid)``.
    """
    grid = tuple(field.shape[-n_spatial:])
    flat = torch.movedim(field, 1, -n_spatial - 1).reshape(-1, field.shape[1], *grid)
    hat = torch.fft.fftn(flat, dim=tuple(range(2, 2 + n_spatial)))
    volume = math.prod(grid)
    return 0.5 * (hat.real**2 + hat.imag**2).sum(dim=1) / volume**2


def shell_spectrum(density: Tensor, *, minlength: int = 0) -> Tensor:
    """
    Sum the energy of a density in each shell.

    The shell count is the larger of ``minlength`` and :func:`largest_shell` + 1. The
    shells sum to the total energy of the density.

    Args:
        density: The energy density, shape ``(N, *grid)``, from
            :func:`fourier_energy_density`.
        minlength: The least number of shells. Default 0.

    Returns:
        The energy in each shell ``0, 1, ...``, shape ``(N, shells)``.
    """
    grid = tuple(density.shape[1:])
    shells = max(largest_shell(grid) + 1, minlength)
    out = density.new_zeros(density.shape[0], shells)
    out.index_add_(
        1,
        shell_index(grid, device=density.device).flatten(),
        density.flatten(start_dim=1),
    )
    return out


def spectral_derivative(
    field: Tensor, axis: int, *, spacing: float | Iterable[float] = 1.0
) -> Tensor:
    """
    Return the derivative of a periodic scalar field along a spatial axis.

    Args:
        field: The scalar field, shape ``(*grid)``.
        axis: The index of the spatial axis.
        spacing: Grid spacing ``dx``, one value for every axis or one value for each
            axis. Default 1.0.

    Returns:
        The derivative, shape ``(*grid)``, in the dtype of *field*.
    """
    grid = tuple(field.shape)
    dx = axis_spacings(grid, spacing)[axis]
    k = (
        2.0
        * math.pi
        * torch.fft.fftfreq(grid[axis], d=dx, dtype=field.dtype, device=field.device)
    )
    k = k.reshape([-1 if i == axis else 1 for i in range(len(grid))])
    axes = tuple(range(len(grid)))
    return torch.fft.ifftn(1j * k * torch.fft.fftn(field, dim=axes), dim=axes).real
