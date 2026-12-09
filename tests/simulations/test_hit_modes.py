# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The random Rogallo modes of the homogeneous isotropic turbulence cases.

A mode depends on the seed and its global index. The tests hold that property, the
statistics of the draws, and the properties of the modes that the synthesis needs: no
divergence, Hermitian symmetry, and zero modes at the mean, the Nyquist planes and the
dealiased band.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.config.project import load_group_module

modes = load_group_module("homogeneous_isotropic_turbulence", "modes")

MASK = (1 << 64) - 1


def reference_splitmix64(key: int, position: int) -> int:
    """Output *position* of SplitMix64 from state *key*, in plain Python integers."""
    z = (key + (position + 1) * 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def spectral_k(grid: tuple[int, ...]) -> list[np.ndarray]:
    """The integer wavenumbers of every mode of *grid*, in FFT order."""
    axes = [np.fft.fftfreq(n, d=1.0 / n) for n in grid]
    return list(np.meshgrid(*axes, indexing="ij"))


GRIDS = [(16, 16), (12, 20), (9, 9), (12, 12, 12), (8, 12, 16), (9, 9, 9)]


@pytest.mark.parametrize("key", [0, 1234567, 2**63 + 5, MASK])
def test_the_counter_generator_is_splitmix64(key: int) -> None:
    positions = np.array([0, 1, 2, 1000, 2**31, 2**40], dtype=np.int64)

    got = modes.splitmix64(key, positions)

    assert [int(v) for v in got] == [
        reference_splitmix64(key, int(p)) for p in positions
    ]


def test_a_draw_depends_on_the_seed_the_stream_and_the_index_only() -> None:
    index = np.arange(5000, dtype=np.int64)
    full = modes.uniform_draws(3, 1, index)
    picked = np.array([7, 4999, 0, 1234], dtype=np.int64)

    np.testing.assert_array_equal(modes.uniform_draws(3, 1, picked), full[picked])
    assert not np.array_equal(full, modes.uniform_draws(4, 1, index))
    assert not np.array_equal(full, modes.uniform_draws(3, 2, index))
    assert full.min() >= 0.0 and full.max() < 1.0


def test_the_draws_are_uniform_and_the_streams_are_uncorrelated() -> None:
    n = 400_000
    index = np.arange(n, dtype=np.int64)
    streams = [modes.uniform_draws(5, s, index) for s in range(3)]
    bound = 5.0 / math.sqrt(n)

    for u in streams:
        assert abs(u.mean() - 0.5) < bound * math.sqrt(1 / 12)
        assert abs(u.var() - 1 / 12) < 5 * math.sqrt(1 / 180 / n)
        counts = np.bincount((u * 50).astype(int), minlength=50)
        chi_squared = ((counts - n / 50) ** 2 / (n / 50)).sum()
        assert chi_squared < 49 + 5 * math.sqrt(2 * 49)
        assert abs(np.corrcoef(u[:-1], u[1:])[0, 1]) < bound
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        assert abs(np.corrcoef(streams[a], streams[b])[0, 1]) < bound


@pytest.mark.parametrize("grid", GRIDS)
def test_the_modes_are_divergence_free_and_hermitian(grid: tuple[int, ...]) -> None:
    k = spectral_k(grid)

    u_hat = modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=9)

    scale = np.abs(u_hat).max()
    assert scale > 0.0
    divergence = sum(k[d] * u_hat[d] for d in range(len(grid)))
    assert np.abs(divergence).max() <= 1e-12 * scale
    axes = tuple(range(1, len(grid) + 1))
    opposite = np.roll(np.flip(u_hat, axis=axes), shift=1, axis=axes)
    np.testing.assert_allclose(opposite, np.conj(u_hat), atol=1e-14 * scale)
    assert np.abs(np.fft.ifftn(u_hat, axes=axes).imag).max() <= 1e-12 * scale


@pytest.mark.parametrize("grid", GRIDS)
def test_the_mean_the_nyquist_planes_and_the_dealiased_band_are_zero(
    grid: tuple[int, ...],
) -> None:
    k = spectral_k(grid)
    u_hat = modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=9)
    zero = np.zeros(grid, dtype=bool)
    zero[(0,) * len(grid)] = True
    for d, n in enumerate(grid):
        plane: list[slice | int] = [slice(None)] * len(grid)
        plane[d] = n // 2
        zero[tuple(plane)] = True
        zero |= np.abs(k[d]) > n // 3

    assert np.abs(u_hat[:, zero]).max() == 0.0
    assert np.linalg.norm(u_hat, axis=0)[~zero].min() > 0.0


def scalar_mode(
    index: tuple[int, ...], grid: tuple[int, ...], u_rms: float, k0: float, seed: int
) -> np.ndarray:
    """
    One Hermitian-paired mode from the formulas of [@Rogallo1981], in plain Python.

    ``u(k)`` is the mode on the unit vectors perpendicular to ``k``, with the phases of
    the draws at the flat index of ``k``. The result is ``(u(k) + conj(u(-k))) / 2``.
    """
    dim = len(grid)
    if any(
        i == n // 2 or abs(np.fft.fftfreq(n, 1.0 / n)[i]) > n // 3
        for i, n in zip(index, grid)
    ):
        return np.zeros(dim, dtype=complex)

    def polarized(i: tuple[int, ...]) -> np.ndarray:
        k = [float(np.fft.fftfreq(n, 1.0 / n)[a]) for a, n in zip(i, grid)]
        magnitude = math.sqrt(sum(c * c for c in k))
        if magnitude == 0.0:
            return np.zeros(dim, dtype=complex)
        x = magnitude / k0
        coefficient = (16.0 * dim / 3.0) * math.sqrt(2.0 / math.pi) * u_rms**2 / k0
        energy = coefficient * x**4 * math.exp(-2.0 * x**2)
        flat = np.array([int(np.ravel_multi_index(i, grid))], dtype=np.int64)
        angle = [
            2 * math.pi * float(modes.uniform_draws(seed, s, flat)[0]) for s in range(3)
        ]
        if dim == 2:
            amplitude = math.sqrt(energy / (2 * math.pi * magnitude))
            return (
                amplitude * np.exp(1j * angle[0]) * np.array([-k[1], k[0]]) / magnitude
            )
        amplitude = math.sqrt(energy / (4 * math.pi * magnitude**2))
        perpendicular = math.hypot(k[0], k[1])
        if perpendicular < 1e-14:
            e1, e2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        else:
            e1 = np.array([k[1], -k[0], 0.0]) / perpendicular
            e2 = np.array([k[0] * k[2], k[1] * k[2], -(perpendicular**2)]) / (
                magnitude * perpendicular
            )
        alpha = amplitude * np.exp(1j * angle[0]) * math.cos(angle[2])
        beta = amplitude * np.exp(1j * angle[1]) * math.sin(angle[2])
        return alpha * e1 + beta * e2

    partner = tuple((-i) % n for i, n in zip(index, grid))
    return 0.5 * (polarized(index) + np.conj(polarized(partner)))


@pytest.mark.parametrize("grid", [(16, 16), (8, 12, 16), (9, 9, 9)])
def test_the_modes_are_the_formulas_of_the_synthesis_at_every_index(
    grid: tuple[int, ...],
) -> None:
    k = spectral_k(grid)
    u_hat = modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=11)
    rng = np.random.RandomState(0)
    indices = [tuple(int(rng.randint(0, n)) for n in grid) for _ in range(300)]
    indices += [(0,) * len(grid), (1,) + (0,) * (len(grid) - 1), (0, 0, 2)[: len(grid)]]

    scale = np.abs(u_hat).max()
    for index in indices:
        expected = scalar_mode(index, grid, 0.05, 4, 11)
        np.testing.assert_allclose(
            u_hat[(slice(None), *index)],
            expected,
            atol=1e-13 * scale,
            err_msg=str(index),
        )


@pytest.mark.parametrize("grid", [(12, 20), (8, 12, 16)])
def test_the_modes_of_a_slab_are_those_of_the_whole_spectrum(
    grid: tuple[int, ...],
) -> None:
    k = spectral_k(grid)
    whole = modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=9)
    window = (slice(3, 7), *(slice(None),) * (len(grid) - 1))

    part = modes.rogallo_modes([c[window] for c in k], grid, u_rms=0.05, k0=4, seed=9)

    np.testing.assert_array_equal(part, whole[(slice(None), *window)])


def test_the_modes_change_with_the_seed_and_repeat_for_one_seed() -> None:
    grid = (12, 12, 12)
    k = spectral_k(grid)

    first = modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=1)

    np.testing.assert_array_equal(
        first, modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=1)
    )
    assert not np.allclose(
        first, modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=2)
    )


def test_the_modes_of_a_mode_and_its_partner_are_independent_draws() -> None:
    """
    The average of two independent modes has half their energy.

    The energy of one mode is ``amplitude^2`` for any angles. The Hermitian average
    ``(u(k) + conj(u(-k))) / 2`` has the expectation ``amplitude^2 / 2`` when the draws
    of ``k`` and ``-k`` are independent. Correlated draws move the ratio away from 1/2.
    """
    grid = (16, 16, 16)
    k = spectral_k(grid)
    k_mag = np.sqrt(sum(c * c for c in k))
    unpaired = modes.passot_pouquet_spectrum(k_mag, 0.05, 4, 3) / (
        4 * math.pi * np.where(k_mag > 0, k_mag, 1.0) ** 2
    )
    kept = (
        np.abs(modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=0)).sum(axis=0) > 0
    )
    expected = unpaired[kept].sum()

    ratios = np.array(
        [
            (np.abs(modes.rogallo_modes(k, grid, u_rms=0.05, k0=4, seed=s)) ** 2).sum()
            / expected
            for s in range(24)
        ]
    )

    standard_error = ratios.std() / math.sqrt(len(ratios))
    assert abs(ratios.mean() - 0.5) < 4 * standard_error


@pytest.mark.parametrize("grid", [(16, 16), (12, 20), (12, 12, 12), (8, 12, 16)])
def test_the_synthesized_field_has_the_target_energy_and_repeats_for_a_seed(
    grid: tuple[int, ...],
) -> None:
    dim = len(grid)
    args = (grid, 0.05, 4, torch.device("cpu"), torch.float64)

    field = modes.synthesize_velocity(*args, 3)

    assert field.shape == (1, dim, *grid)
    kinetic = 0.5 * field.square().sum(dim=1).mean().item()
    assert kinetic == pytest.approx(0.5 * dim * 0.05**2, rel=1e-12)
    torch.testing.assert_close(field, modes.synthesize_velocity(*args, 3))
    assert not torch.allclose(field, modes.synthesize_velocity(*args, 4))


def test_the_synthesized_field_does_not_depend_on_the_precision() -> None:
    grid = (12, 12, 12)
    cpu = torch.device("cpu")

    wide = modes.synthesize_velocity(grid, 0.05, 4, cpu, torch.float64, 3)
    narrow = modes.synthesize_velocity(grid, 0.05, 4, cpu, torch.float32, 3)

    assert narrow.dtype == torch.float32
    torch.testing.assert_close(narrow.double(), wide, rtol=1e-5, atol=1e-5 * 0.05)


@pytest.mark.gpu
@pytest.mark.parametrize("grid", [(32, 32), (16, 16, 16)])
def test_the_synthesized_field_is_the_same_on_the_gpu_and_the_cpu(
    grid: tuple[int, ...],
) -> None:
    args = (grid, 0.05, 4)

    on_cpu = modes.synthesize_velocity(*args, torch.device("cpu"), torch.float64, 3)
    on_gpu = modes.synthesize_velocity(*args, torch.device("cuda"), torch.float64, 3)

    scale = on_cpu.abs().max().item()
    assert (on_gpu.cpu() - on_cpu).abs().max().item() <= 1e-12 * scale
