# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The strain rate of a periodic velocity field in plain NumPy, for tests to compare
with."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt


def strain_by_numpy_fft(velocity: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Return ``S_ab = (d_a u_b + d_b u_a) / 2`` of a periodic field on a unit-spacing
    grid.

    The derivative along axis ``a`` is ``ifft(i 2 pi fftfreq(N_a) fft(u))``. The function
    shares no code with neurde.

    Args:
        velocity: The velocity, shape ``(D, *grid)``.

    Returns:
        The symmetric strain rate, shape ``(D, D, *grid)``.
    """
    dim = velocity.shape[0]
    grid = velocity.shape[1:]
    axes = tuple(range(dim))
    spectrum = [np.fft.fftn(velocity[b], axes=axes) for b in range(dim)]
    wavenumber = np.meshgrid(
        *(2.0 * math.pi * np.fft.fftfreq(n) for n in grid), indexing="ij"
    )
    # derivative[a][b] = d_a u_b
    derivative = [
        [
            np.fft.ifftn(1j * wavenumber[a] * spectrum[b], axes=axes).real
            for b in range(dim)
        ]
        for a in range(dim)
    ]
    return np.array(
        [
            [0.5 * (derivative[a][b] + derivative[b][a]) for b in range(dim)]
            for a in range(dim)
        ]
    )


def poisson_residual(
    velocity: npt.NDArray[np.float64],
    pressure: npt.NDArray[np.float64],
    rho0: float,
) -> tuple[float, float]:
    """
    Return the residual of ``laplacian(p) = -rho0 d_a d_b (u_a u_b)`` and its scale.

    Both sides are evaluated in Fourier space on a unit-spacing periodic grid, at every
    mode but the mean and the Nyquist planes. The residual is the largest modulus of ``-k^2 p_hat -
    rho0 k_a k_b FT(u_a u_b)``. The scale is the largest modulus of the second term.

    Args:
        velocity: The velocity, shape ``(D, *grid)``.
        pressure: The pressure fluctuation, shape ``grid``.
        rho0: The reference density.

    Returns:
        The pair ``(residual, scale)``.
    """
    dim = velocity.shape[0]
    grid = velocity.shape[1:]
    axes = tuple(range(dim))
    k = np.meshgrid(*(2.0 * math.pi * np.fft.fftfreq(n) for n in grid), indexing="ij")
    k_squared = sum(c * c for c in k)
    source = sum(
        k[a] * k[b] * np.fft.fftn(velocity[a] * velocity[b], axes=axes)
        for a in range(dim)
        for b in range(dim)
    )
    residual = -k_squared * np.fft.fftn(pressure, axes=axes) - rho0 * source
    modes = np.meshgrid(*(np.fft.fftfreq(n) * n for n in grid), indexing="ij")
    # A mode at +-N/2 is its own partner, and a product of two wavenumbers there changes
    # sign under the partner map, so the real field has no derivative term at it.
    compared = k_squared > 0
    for m, n in zip(modes, grid):
        compared &= 2 * np.abs(m) != n
    return (
        float(np.abs(residual[compared]).max()),
        float(np.abs(rho0 * source[compared]).max()),
    )
