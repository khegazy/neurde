# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The random Rogallo modes of the homogeneous isotropic turbulence initial condition.

The serial initializer synthesizes the velocity of the whole grid with the functions
of this file. The distributed initializer calls ``rogallo_modes`` for the spectral slab
of each rank. A mode depends on the
seed and on its global index and on nothing else, so the field is the same on one rank
and on many, and on any device. The file is separate because both initializers need it.
It imports no library of the multi-rank path, so the serial path never loads ``mpi4py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch
from neurde.api.runtime import (
    global_mode_index,
    local_fftfreq_grid,
    partner_mode_index,
)

# The increment of the state of SplitMix64, and the two multipliers of its finalizer.
_GAMMA = 0x9E3779B97F4A7C15
_MULTIPLY_1 = 0xBF58476D1CE4E5B9
_MULTIPLY_2 = 0x94D049BB133111EB
_WORD = (1 << 64) - 1


def splitmix64(key: int, counter: npt.NDArray[np.int64]) -> npt.NDArray[np.uint64]:
    """
    Return the outputs of the SplitMix64 generator at the given positions.

    The state of the generator after ``n + 1`` steps is ``key + (n + 1) * gamma``. The
    output at position ``n`` is the finalizer of that state ([@Steele2014]). The state is
    an arithmetic progression, so any position is computed without the ones before it.

    Args:
        key: The initial state, an integer of 64 bits.
        counter: The positions ``n`` to read, non-negative integers.

    Returns:
        The 64-bit outputs, shaped like *counter*.
    """
    with np.errstate(over="ignore"):
        z = np.uint64(key) + (counter.astype(np.uint64) + np.uint64(1)) * np.uint64(
            _GAMMA
        )
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_MULTIPLY_1)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_MULTIPLY_2)
        return z ^ (z >> np.uint64(31))


def uniform_draws(
    seed: int, stream: int, flat_index: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """
    Return the uniform draws of one stream of a seed at the given mode indices.

    The key of the stream is the output at position ``stream`` of the generator that
    starts at ``seed``. The draw of a mode is the output of the generator that starts at
    that key, at the position of the mode. The draw depends on the three integers only.

    Args:
        seed: The seed, a non-negative integer.
        stream: The number of the stream, a non-negative integer. Two streams of one seed
            are independent.
        flat_index: The flat global index of each mode, non-negative integers.

    Returns:
        The draws in ``[0, 1)``, shaped like *flat_index*.
    """
    key = int(splitmix64(seed & _WORD, np.array([stream], dtype=np.int64))[0])
    return (splitmix64(key, flat_index) >> np.uint64(11)).astype(np.float64) * 2.0**-53


def passot_pouquet_spectrum(
    k_mag: npt.NDArray[np.float64], u_rms: float, k0: float, dim: int
) -> npt.NDArray[np.float64]:
    """
    Return the Passot-Pouquet energy spectrum ([@Passot1987]).

    The form is the same in all dimensions: ``E(k) = A (k/k0)^4 exp(-2 (k/k0)^2)``. The
    coefficient ``A`` follows from ``integral E(k) dk = K``, the kinetic energy
    ``K = (dim/2) u_rms^2``, with ``u_rms`` the rms of one component. The integral
    ``integral (k/k0)^4 exp(-2 (k/k0)^2) dk`` is ``(3/32) sqrt(pi/2) k0``. Hence
    ``A = (16 dim / 3) sqrt(2/pi) u_rms^2 / k0``. The 3D form is that of
    [@Lee1991, Eq. 2.1].

    Args:
        k_mag: The wavenumber magnitudes, any shape.
        u_rms: The target rms velocity of one component.
        k0: The peak wavenumber.
        dim: The spatial dimension.

    Returns:
        The spectrum, shaped like *k_mag*, with ``E(0) = 0``.
    """
    coefficient = (16.0 * dim / 3.0) * math.sqrt(2.0 / math.pi) * u_rms**2 / k0
    x = k_mag / k0
    return np.where(k_mag > 0, coefficient * x**4 * np.exp(-2.0 * x**2), 0.0)


def _polarized_modes(
    k: Sequence[npt.NDArray[np.float64]],
    energy: npt.NDArray[np.float64],
    flat_index: npt.NDArray[np.int64],
    seed: int,
) -> npt.NDArray[np.complex128]:
    """
    Return the divergence-free mode at each wavevector.

    The random phases are those of its index. In 3D the mode is ``alpha e1 + beta e2`` on the two unit vectors perpendicular to
    ``k``, with ``alpha = a exp(i theta_1) cos(phi)`` and
    ``beta = a exp(i theta_2) sin(phi)``, the amplitude ``a = sqrt(E / (4 pi k^2))`` and
    the angles uniform on ``[0, 2 pi)`` ([@Rogallo1981, App. B]). In 2D the mode is
    ``a exp(i theta) e_perp`` with ``e_perp = (-ky, kx) / k`` and
    ``a = sqrt(E / (2 pi k))``. A wavevector with no energy gives a zero mode.

    Returns:
        The D complex components, shape ``(D, *k.shape)``.
    """
    dim = len(k)
    k_mag = np.sqrt(sum(c * c for c in k))
    safe_mag = np.where(k_mag > 0, k_mag, 1.0)
    two_pi = 2.0 * math.pi
    theta1 = two_pi * uniform_draws(seed, 0, flat_index)
    if dim == 2:
        amplitude = np.sqrt(energy / (two_pi * safe_mag))
        phase = amplitude * np.exp(1j * theta1)
        return np.stack([-k[1] / safe_mag * phase, k[0] / safe_mag * phase])

    theta2 = two_pi * uniform_draws(seed, 1, flat_index)
    phi = two_pi * uniform_draws(seed, 2, flat_index)
    amplitude = np.sqrt(energy / (2.0 * two_pi * safe_mag**2))
    alpha = amplitude * np.exp(1j * theta1) * np.cos(phi)
    beta = amplitude * np.exp(1j * theta2) * np.sin(phi)

    k_perp = np.hypot(k[0], k[1])
    along_z = k_perp < 1e-14
    safe_perp = np.where(along_z, 1.0, k_perp)
    zero = np.zeros_like(k_mag)
    one = np.ones_like(k_mag)
    e1 = np.stack(
        [
            np.where(along_z, one, k[1] / safe_perp),
            np.where(along_z, zero, -k[0] / safe_perp),
            zero,
        ]
    )
    e2 = np.stack(
        [
            np.where(along_z, zero, k[0] * k[2] / (safe_mag * safe_perp)),
            np.where(along_z, one, k[1] * k[2] / (safe_mag * safe_perp)),
            np.where(along_z, zero, -k_perp / safe_mag),
        ]
    )
    return alpha * e1 + beta * e2


def rogallo_modes(
    k_components: Sequence[npt.NDArray[np.float64]],
    grid_shape: tuple[int, ...],
    *,
    u_rms: float,
    k0: float,
    seed: int,
) -> npt.NDArray[np.complex128]:
    """
    Return the Fourier coefficients of the random velocity of a periodic box.

    The velocity is the random-phase synthesis of [@Rogallo1981] with the
    Passot-Pouquet spectrum. The function evaluates the modes of any hyperslab of the
    spectrum. The mode at ``k`` is ``(u(k) + conj(u(-k))) / 2``, where ``u`` is the
    polarized mode of the index of its wavevector, so that the inverse transform is
    real. The function sets to zero the mean mode and the modes with ``|k_i| > N_i / 3``
    ([@Orszag1971]), which keeps the product of two fields free of aliasing. The band
    contains the Nyquist planes ([@OrszagPatterson1972]; [@Rogallo1981]) of every grid with
    four or more cells along each axis.

    Args:
        k_components: The integer wavenumber of each axis on the hyperslab, one array of
            the hyperslab's shape for each axis, in the order of ``np.fft.fftfreq``.
        grid_shape: The number of cells along each axis of the whole grid.
        u_rms: The target rms velocity of one component.
        k0: The peak wavenumber of the spectrum.
        seed: The seed of the random phases.

    Returns:
        The coefficients of the D velocity components, shape ``(D, *hyperslab)``. The
        energy is that of the spectrum before the caller rescales it.

    Raises:
        ValueError: If the grid has neither 2 nor 3 axes.
    """
    dim = len(grid_shape)
    if dim not in (2, 3):
        raise ValueError(f"Unsupported spatial dimension D={dim}; must be 2 or 3.")
    k = [np.asarray(c, dtype=np.float64) for c in k_components]
    index = tuple(np.rint(c).astype(np.int64) % n for c, n in zip(k, grid_shape))
    partner = tuple(partner_mode_index(i, n) for i, n in zip(index, grid_shape))
    k_mag = np.sqrt(sum(c * c for c in k))
    energy = passot_pouquet_spectrum(k_mag, u_rms, k0, dim)

    here = _polarized_modes(k, energy, global_mode_index(index, grid_shape), seed)
    opposite = _polarized_modes(
        [-c for c in k], energy, global_mode_index(partner, grid_shape), seed
    )
    keep = k_mag > 0
    for c, n in zip(k, grid_shape):
        keep &= np.abs(c) <= n // 3
    return 0.5 * (here + np.conj(opposite)) * keep


def synthesize_velocity(
    grid_shape: tuple[int, ...],
    u_rms: float,
    k0: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    """
    Return a divergence-free velocity field by the Rogallo synthesis, in 2D or 3D.

    The modes are those of `rogallo_modes` for the whole spectrum. The inverse transform
    runs on *device*. The function then rescales the field to the kinetic energy
    ``K = (D/2) u_rms^2`` exactly. A mode depends on the seed and its index only, so the
    field does not depend on the device and is the field that the distributed initializer
    gives on any number of ranks.

    Args:
        grid_shape: The number of cells along each axis, two or three.
        u_rms: The target rms velocity of one component.
        k0: The peak wavenumber, an integer mode index.
        device: The device of the result.
        dtype: The floating-point type of the result.
        seed: The seed of the random phases.

    Returns:
        The real-space velocity, shape ``(1, D, *grid_shape)``.
    """
    dim = len(grid_shape)
    k_components, _ = local_fftfreq_grid(
        grid_shape, tuple(slice(0, n) for n in grid_shape)
    )
    u_hat = torch.from_numpy(
        rogallo_modes(k_components, grid_shape, u_rms=u_rms, k0=k0, seed=seed)
    ).to(device)
    velocity = torch.fft.ifftn(u_hat, dim=list(range(1, dim + 1))).real
    kinetic = 0.5 * velocity.square().sum(dim=0).mean()
    velocity = velocity * torch.sqrt(0.5 * dim * u_rms**2 / kinetic)
    return velocity.to(dtype).unsqueeze(0)
