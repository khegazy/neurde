# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spectral identities of the periodic-flow numerics: `neurde/diagnostics/periodic/numerics.py`.

The grid is odd (no Nyquist mode), so each identity holds to rounding on any periodic
field.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from neurde.diagnostics.periodic import (
    inertial_range_statistics,
    local_structure_exponents,
    longitudinal_structure_functions,
    strain_rate_tensor,
)
from neurde.diagnostics.periodic.numerics import (
    kinetic_energy,
    palinstrophy_from_vorticity,
    shell_energy_spectrum,
)
from tests.support import strategies as st_k
from tests.support.spectral import strain_by_numpy_fft

N = 7


@pytest.mark.property
@settings(max_examples=30)
@given(velocity=st_k.signed_tensor((2, N, N), bound=3.0))
def test_the_shell_spectrum_sums_to_the_kinetic_energy_without_the_mean_flow(
    velocity: torch.Tensor,
) -> None:
    field = velocity.numpy()
    mean = field.mean(axis=(1, 2))
    fluctuation = field - mean[:, None, None]

    shells, energy = shell_energy_spectrum(field)

    assert shells[0] == 1
    assert energy.sum() == pytest.approx(kinetic_energy(fluctuation), abs=1e-9)


def test_structure_functions_match_direct_axis_aligned_moments():
    rng = np.random.default_rng(1234)
    velocity = rng.normal(size=(3, 6, 5, 4))
    separations = np.array([1, 2])
    directions = (0, 2)
    orders = (2, 4)

    stats = longitudinal_structure_functions(
        velocity,
        separations=separations,
        orders=orders,
        directions=directions,
    )

    np.testing.assert_array_equal(stats["separation"], separations.astype(np.float64))
    for order in orders:
        expected = []
        for separation in separations:
            directional_moments = []
            for axis in directions:
                shifted = np.roll(velocity[axis], shift=-int(separation), axis=axis)
                increment = shifted - velocity[axis]
                directional_moments.append(np.mean(increment**order))
            expected.append(np.mean(directional_moments))
        np.testing.assert_allclose(stats[f"S{order}"], expected, rtol=1e-14)

    np.testing.assert_allclose(
        stats["structure_kurtosis"],
        stats["S4"] / stats["S2"] ** 2,
        rtol=1e-14,
    )


def test_local_structure_exponents_and_ess_match_power_laws():
    separations = np.arange(1, 65, dtype=np.float64)
    structure_functions = {
        "separation": separations,
        "S2": 1.7 * separations ** (2.0 / 3.0),
        "S4": 0.9 * separations ** (4.0 / 3.0),
    }

    stats = local_structure_exponents(structure_functions, orders=(2, 4))

    np.testing.assert_allclose(stats["xi2"], 2.0 / 3.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(stats["xi4"], 4.0 / 3.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        stats["ess_xi4_over_xi2"],
        2.0,
        rtol=1e-12,
        atol=1e-12,
    )


def test_inertial_range_statistics_keeps_dimension_agnostic_shape():
    rng = np.random.default_rng(4321)
    for dim, grid_shape in ((2, (8, 7)), (3, (6, 5, 4))):
        velocity = rng.normal(size=(dim, *grid_shape))
        stats = inertial_range_statistics(
            velocity,
            separations=[1, 2],
            orders=(2, 4),
        )

        assert stats["separation"].shape == (2,)
        for key in ("S2", "S4", "structure_kurtosis", "xi2", "xi4", "ess_xi4_over_xi2"):
            assert key in stats
            assert stats[key].shape == (2,)


def _plane_wave(shape: tuple[int, ...]) -> np.ndarray:
    """One wave along the first axis, ``sin(2 pi x / n)``: exact on a periodic grid."""
    x = np.arange(shape[0]) / shape[0]
    wave = np.sin(2.0 * np.pi * x).reshape(-1, *(1,) * (len(shape) - 1))
    return np.broadcast_to(wave, shape).copy()


@pytest.mark.parametrize("shape", [(6, 4, 5), (3, 4, 5)], ids=["n6", "n3"])
def test_the_palinstrophy_of_a_scalar_field_on_a_3d_grid_is_the_gradient_energy(
    shape: tuple[int, ...],
) -> None:
    """A scalar on a 3D grid is one field, even when its first axis has 3 cells."""
    field = _plane_wave(shape)
    wavenumber = 2.0 * np.pi / shape[0]

    assert palinstrophy_from_vorticity(field) == pytest.approx(
        0.25 * wavenumber**2, rel=1e-12
    )


def test_the_palinstrophy_of_a_3d_vector_field_sums_its_components() -> None:
    field = _plane_wave((3, 6, 4, 5))
    scalar = palinstrophy_from_vorticity(field[0])

    assert palinstrophy_from_vorticity(field) == pytest.approx(3.0 * scalar, rel=1e-12)


@pytest.mark.parametrize("shape", [(2, 6, 4, 5), (3, 2, 4, 5, 6)])
def test_the_palinstrophy_refuses_a_field_that_is_neither_scalar_nor_a_3_vector(
    shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="neither a scalar field"):
        palinstrophy_from_vorticity(np.zeros(shape))


def smooth_field_and_strain(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """A periodic velocity of a few resolved modes, and its strain rate by calculus."""
    n = 12
    index = np.indices((n,) * dim).astype(np.float64)
    a, b, c = 2 * np.pi / n, 2 * np.pi * 2 / n, 2 * np.pi * 3 / n
    x, y = index[0], index[1]
    if dim == 2:
        velocity = np.stack(
            [np.sin(a * x) * np.sin(b * y), np.cos(a * x) * np.cos(b * y)]
        )
        strain = np.zeros((2, 2, n, n))
        strain[0, 0] = a * np.cos(a * x) * np.sin(b * y)
        strain[1, 1] = -b * np.cos(a * x) * np.sin(b * y)
        strain[0, 1] = strain[1, 0] = 0.5 * (b - a) * np.sin(a * x) * np.cos(b * y)
        return velocity, strain
    z = index[2]
    velocity = np.stack(
        [
            0.7 * np.sin(a * x) * np.sin(b * y),
            1.3 * np.cos(c * z + 0.3),
            0.9 * np.sin(a * x + c * z),
        ]
    )
    strain = np.zeros((3, 3, n, n, n))
    strain[0, 0] = 0.7 * a * np.cos(a * x) * np.sin(b * y)
    strain[2, 2] = 0.9 * c * np.cos(a * x + c * z)
    strain[0, 1] = strain[1, 0] = 0.5 * 0.7 * b * np.sin(a * x) * np.cos(b * y)
    strain[0, 2] = strain[2, 0] = 0.5 * 0.9 * a * np.cos(a * x + c * z)
    strain[1, 2] = strain[2, 1] = -0.5 * 1.3 * c * np.sin(c * z + 0.3)
    return velocity, strain


@pytest.mark.parametrize("dim", [2, 3])
def test_the_strain_rate_of_resolved_modes_is_the_derivative_of_calculus(
    dim: int,
) -> None:
    velocity, exact = smooth_field_and_strain(dim)

    library = strain_rate_tensor(torch.from_numpy(velocity)).numpy()

    scale = np.abs(exact).max()
    assert np.abs(library - exact).max() <= 1e-13 * scale
    assert np.abs(strain_by_numpy_fft(velocity) - exact).max() <= 1e-13 * scale
    batched = strain_rate_tensor(torch.from_numpy(velocity)[None]).numpy()
    np.testing.assert_array_equal(batched, library)
