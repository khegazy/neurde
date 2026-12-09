# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Forecast scores of a periodic 2D velocity field against its reference.

The scores are the forecast metrics of [@LaraBenitez2026]. A prediction ``u`` and a reference ``u_ref`` are
velocity fields of shape ``(2, nx, ny)`` on one periodic grid at the same time. The
vorticity is ``w = d_x u_y - d_y u_x``, computed spectrally. ``E(k)`` is the
integer-shell kinetic-energy spectrum of
:func:`neurde.diagnostics.periodic.numerics.shell_energy_spectrum`.

The file is separate from ``numerics`` because it scores one prediction against a
reference, and the numerics describe one field.
``experiments/entropic_learned_closure/tables.py`` imports it, and ``neurde.public`` lists
``ForecastScores`` and ``forecast_scores``.

The scores are:

* The velocity error ``|u - u_ref|_2 / |u_ref|_2`` and the vorticity error
  ``|w - w_ref|_2 / |w_ref|_2``. Each norm runs over every grid point and, for the
  velocity, every component.
* The vorticity correlation, the pointwise Pearson correlation of ``w`` and ``w_ref``.
* The spectrum RMSE ``(mean_{k in A} (log10 E - log10 E_ref)^2)^(1/2)`` over the active
  shells ``A = {k : E_ref(k) > 1e-12 max E_ref}``.
* The high-k ratio. It is the fraction of the energy in the shells ``k >= N/4`` of the
  prediction, divided by the same fraction of the reference. A value of 1 is the
  reference's fraction. A value above 1 is excess grid-scale energy.
* The palinstrophy ratio ``P / P_ref``, with ``P = 0.5 <|grad w|^2>``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neurde.diagnostics.periodic.numerics import shell_energy_spectrum

ACTIVE_SHELL_FRACTION = 1.0e-12
"""A shell is scored when its reference energy exceeds this fraction of the largest."""

HIGH_K_FRACTION = 4
"""The high-wavenumber shells are ``k >= N / HIGH_K_FRACTION``."""

type Field = NDArray[np.floating]


@dataclass(frozen=True)
class ForecastScores:
    """
    The scores of one prediction against its reference.

    Args:
        velocity_error: Relative L2 error of the velocity,
            ``|u - u_ref|_2 / |u_ref|_2``.
        vorticity_correlation: Pointwise Pearson correlation of the vorticity with the
            reference vorticity. The range is -1 to 1.
        vorticity_error: Relative L2 error of the vorticity.
        spectrum_rmse: Root mean square of ``log10 E - log10 E_ref`` over the active
            shells.
        high_k_ratio: Fraction of the energy in the high-wavenumber shells, divided by
            the same fraction of the reference. A value of 1 matches the reference.
        palinstrophy_ratio: Palinstrophy of the prediction divided by that of the
            reference.
    """

    velocity_error: float
    vorticity_correlation: float
    vorticity_error: float
    spectrum_rmse: float
    high_k_ratio: float
    palinstrophy_ratio: float


def _wavenumbers(shape: tuple[int, ...]) -> Sequence[Field]:
    """Return the integer FFT wavenumbers of each axis, shaped to broadcast."""
    axes = [np.fft.fftfreq(n, d=1.0 / n) for n in shape]
    return np.meshgrid(*axes, indexing="ij")


def spectral_vorticity(velocity: Field) -> Field:
    """
    Compute the vorticity ``d_x u_y - d_y u_x`` of a velocity field by FFT.

    The wavenumbers are the integers ``m``, so the derivative is per unit of the domain
    side and not per grid spacing. The scores here are ratios, and the ratios cancel
    this scale.

    Args:
        velocity: Velocity, shape ``(2, nx, ny)``.

    Returns:
        The vorticity, shape ``(nx, ny)``.
    """
    kx, ky = _wavenumbers(velocity.shape[1:])
    ux, uy = np.fft.fftn(velocity[0]), np.fft.fftn(velocity[1])
    return np.fft.ifftn(2j * np.pi * (kx * uy - ky * ux)).real


def palinstrophy(vort: Field) -> float:
    """
    Compute ``0.5 <|grad w|^2>`` of a periodic scalar field, by Parseval over its FFT.

    The gradient uses the wavenumber scale of ``spectral_vorticity``.

    Args:
        vort: Periodic scalar field, shape ``(nx, ny)``.

    Returns:
        The palinstrophy of the field.
    """
    kx, ky = _wavenumbers(vort.shape)
    energy = np.abs(np.fft.fftn(vort)) ** 2 / vort.size**2
    return float(0.5 * np.sum((2 * np.pi) ** 2 * (kx**2 + ky**2) * energy))


def _relative_error(value: Field, reference: Field) -> float:
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def _correlation(a: Field, b: Field) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def forecast_scores(velocity: Field, reference: Field) -> ForecastScores:
    """
    Score a predicted velocity field against its reference.

    The spectra of both fields leave out the zero shell. The high-k ratio counts the
    shells ``k >= nx // HIGH_K_FRACTION``.

    Args:
        velocity: Predicted velocity, shape ``(2, nx, ny)``.
        reference: Reference velocity on the same grid and at the same time, shape
            ``(2, nx, ny)``.

    Returns:
        The six scores.

    Examples:
        >>> import math
        >>> import numpy as np
        >>> from neurde.api.evaluation import forecast_scores
        >>> reference = np.random.default_rng(0).standard_normal((2, 32, 32))

        A field that is the reference has the best score of each kind:

        >>> scores = forecast_scores(reference, reference)
        >>> scores.velocity_error, scores.vorticity_correlation, scores.high_k_ratio
        (0.0, 1.0, 1.0)

        A field 10 % too strong keeps its shape. So the correlation and the high-k
        ratio stay at 1, the errors are 0.1, and the palinstrophy is 1.1 squared:

        >>> scores = forecast_scores(1.1 * reference, reference)
        >>> round(scores.velocity_error, 6), round(scores.palinstrophy_ratio, 6)
        (0.1, 1.21)
        >>> round(scores.spectrum_rmse, 6) == round(math.log10(1.21), 6)
        True
    """
    vort, ref_vort = spectral_vorticity(velocity), spectral_vorticity(reference)
    shells, energy = shell_energy_spectrum(velocity)
    _, ref_energy = shell_energy_spectrum(reference)
    active = ref_energy > ACTIVE_SHELL_FRACTION * ref_energy.max()
    rmse = np.sqrt(
        np.mean((np.log10(energy[active]) - np.log10(ref_energy[active])) ** 2)
    )
    high = shells >= velocity.shape[1] // HIGH_K_FRACTION
    return ForecastScores(
        velocity_error=_relative_error(velocity, reference),
        vorticity_correlation=_correlation(vort, ref_vort),
        vorticity_error=_relative_error(vort, ref_vort),
        spectrum_rmse=float(rmse),
        high_k_ratio=float(
            (energy[high].sum() / energy.sum())
            / (ref_energy[high].sum() / ref_energy.sum())
        ),
        palinstrophy_ratio=palinstrophy(vort) / palinstrophy(ref_vort),
    )
