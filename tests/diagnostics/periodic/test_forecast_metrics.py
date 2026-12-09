# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.diagnostics.periodic.forecast_metrics`: the forecast scores of the entropic
learned closure paper (Appendix G.7), against fields whose scores are known in closed form."""

from __future__ import annotations

import numpy as np
import pytest
from neurde.diagnostics.periodic.forecast_metrics import (
    forecast_scores,
    palinstrophy,
    spectral_vorticity,
)

N = 32


def _taylor_green(n: int = N, amplitude: float = 1.0) -> np.ndarray:
    """``u = (sin x cos y, -cos x sin y)`` on the periodic unit square: a smooth,
    divergence-free field whose vorticity, per unit of the unit-length domain, is ``4 pi
    sin x sin y`` (x, y = 2 pi i / n)."""
    x = 2 * np.pi * np.arange(n) / n
    gx, gy = np.meshgrid(x, x, indexing="ij")
    return amplitude * np.stack([np.sin(gx) * np.cos(gy), -np.cos(gx) * np.sin(gy)])


def _turbulence(seed: int = 0, n: int = N, decay: float = 6.0) -> np.ndarray:
    """A random divergence-free field with energy over a range of shells."""
    rng = np.random.default_rng(seed)
    stream = np.fft.fftn(rng.standard_normal((n, n)))
    k = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    stream *= np.exp(-np.sqrt(kx**2 + ky**2) / decay)
    ux = np.fft.ifftn(2j * np.pi * ky * stream).real
    uy = np.fft.ifftn(-2j * np.pi * kx * stream).real
    return np.stack([ux, uy])


def test_the_vorticity_of_a_taylor_green_field_is_its_analytic_one() -> None:
    x = 2 * np.pi * np.arange(N) / N
    gx, gy = np.meshgrid(x, x, indexing="ij")

    np.testing.assert_allclose(
        spectral_vorticity(_taylor_green()),
        4 * np.pi * np.sin(gx) * np.sin(gy),
        atol=1e-12,
    )


def test_the_palinstrophy_of_a_single_mode_is_its_wavenumber_squared_times_enstrophy() -> (
    None
):
    omega = _taylor_green()[0] * 0 + np.cos(
        2 * np.pi * 3 * np.arange(N)[:, None] / N
    ) * np.ones((N, N))

    enstrophy = 0.5 * np.mean(omega**2)
    np.testing.assert_allclose(
        palinstrophy(omega), (2 * np.pi * 3) ** 2 * enstrophy, rtol=1e-12
    )


def test_a_prediction_equal_to_its_reference_scores_perfectly() -> None:
    field = _turbulence()

    scores = forecast_scores(field, field)

    assert scores.velocity_error == pytest.approx(0.0, abs=1e-14)
    assert scores.vorticity_error == pytest.approx(0.0, abs=1e-14)
    assert scores.vorticity_correlation == pytest.approx(1.0)
    assert scores.spectrum_rmse == pytest.approx(0.0, abs=1e-12)
    assert scores.high_k_ratio == pytest.approx(1.0)
    assert scores.palinstrophy_ratio == pytest.approx(1.0)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_a_scaled_prediction_has_the_errors_and_ratios_of_its_factor(
    factor: float,
) -> None:
    reference = _turbulence()

    scores = forecast_scores(factor * reference, reference)

    assert scores.velocity_error == pytest.approx(abs(factor - 1))
    assert scores.vorticity_error == pytest.approx(abs(factor - 1))
    assert scores.vorticity_correlation == pytest.approx(1.0)
    assert scores.spectrum_rmse == pytest.approx(2 * abs(np.log10(factor)))
    assert scores.high_k_ratio == pytest.approx(1.0)
    assert scores.palinstrophy_ratio == pytest.approx(factor**2)


def test_a_reversed_flow_is_anticorrelated_with_a_unit_error_of_two() -> None:
    reference = _turbulence()

    scores = forecast_scores(-reference, reference)

    assert scores.vorticity_correlation == pytest.approx(-1.0)
    assert scores.velocity_error == pytest.approx(2.0)
    assert scores.spectrum_rmse == pytest.approx(0.0, abs=1e-12)


def test_grid_scale_noise_raises_the_high_wavenumber_fraction_and_the_palinstrophy() -> (
    None
):
    reference = _taylor_green() + 1.0e-3 * _turbulence(decay=2.0)
    rng = np.random.default_rng(1)
    noisy = reference + 0.05 * rng.standard_normal(reference.shape)

    scores = forecast_scores(noisy, reference)

    assert scores.high_k_ratio > 5.0
    assert scores.palinstrophy_ratio > 5.0
    assert scores.vorticity_correlation < 0.9


def test_a_prediction_that_lost_its_small_scales_has_a_high_k_ratio_below_one() -> None:
    reference = _turbulence()
    k = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    keep = (np.sqrt(kx**2 + ky**2) < N / 4).astype(float)
    smooth = np.stack(
        [np.fft.ifftn(np.fft.fftn(component) * keep).real for component in reference]
    )

    scores = forecast_scores(smooth, reference)

    assert scores.high_k_ratio < 0.1
    assert scores.palinstrophy_ratio < 1.0


def test_a_shell_the_reference_does_not_populate_is_not_scored() -> None:
    reference = _taylor_green()
    perturbed = reference + 1.0e-9 * _turbulence()

    scores = forecast_scores(perturbed, reference)

    assert scores.spectrum_rmse < 1e-6


def test_the_shell_at_a_quarter_of_the_grid_counts_as_high_wavenumber() -> None:
    """``k >= N/4``: a mode in shell N/4 is the smallest scale the ratio looks at."""
    k = N // 4
    x = 2 * np.pi * np.arange(N) / N
    gx, gy = np.meshgrid(x, x, indexing="ij")
    large = np.stack([np.sin(gy), np.zeros((N, N))])
    small = np.stack([np.sin(k * gy), np.zeros((N, N))])
    reference = large + small
    doubled = large + 2 * small

    scores = forecast_scores(doubled, reference)

    energy = {"large": 0.25, "small": 0.25}  # 0.5 <sin^2> per component, per mode
    fraction = (4 * energy["small"]) / (energy["large"] + 4 * energy["small"])
    reference_fraction = energy["small"] / (energy["large"] + energy["small"])
    assert scores.high_k_ratio == pytest.approx(fraction / reference_fraction)
