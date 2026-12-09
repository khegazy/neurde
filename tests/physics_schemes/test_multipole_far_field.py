# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The multipole sources radiate the field the wave equation says they do, on every physics
that carries them.

[@Xiao2025, Eq. 21] recovered from [@Xiao2025, Eqs. 19-20]: for small fluctuations

    d_tt rho - c_s^2 laplacian rho = d_t q - div (F + G),   G_i = d_i B_i + sum_{j != i} d_j b_i,

so a time-harmonic source of angular frequency ``w`` radiates, in two dimensions, the
outgoing Green's function ``G(r) = (i/4) H0(k r)``, ``k = w / c_s``, and its first and second
derivatives: a monopole ``w/c_s^2 G``, a dipole ``(1/c_s^2) grad G . d``, a longitudinal
quadrupole ``(1/c_s^2) d_x^2 G`` and a lateral one ``(1/c_s^2) d_x d_y G`` (amplitude, times
the authored amplitude and the source's discrete weight). Each source is stepped in a
periodic box from a fluid at rest, the density at a few points is projected on ``sin(w t)``
and ``cos(w t)`` over the last period before the periodic image arrives, and the amplitude is
compared with the sum of that kernel over the source's own weights: the pattern's lobes to
3 %, its nulls to 2e-3 of a lobe.

This is the check that the force of a quadrupole was a factor ``1 / (1 - 1/2 tau)`` too weak
(its ratio to this solution was 0.002), which no moment identity could see. The regime is the
linear one (``Ma ~ 1e-3``, a source a few cells wide against a 24-cell wavelength): it says
nothing about a mean flow or a nonlinear amplitude.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from neurde.config.common.sources import MultipoleSourceType
from scipy.special import hankel1
from tests.support.acoustic_standing_wave import SOUND_SPEED
from tests.support.multipole import (
    CENTER,
    PHYSICS,
    harmonic_coefficients,
    sinusoidal_source,
    source_run,
)

OMEGA = 0.15
WIDTH = 2.0
AMPLITUDE = 1e-3
STEPS = 190
WAVENUMBER = OMEGA / SOUND_SPEED
PERIOD = 2.0 * np.pi / OMEGA
LOBE_TOLERANCE = 0.03
NULL_FRACTION = 2e-3


def green(r: np.ndarray) -> np.ndarray:
    return 0.25j * hankel1(0, WAVENUMBER * r)


def green_r(r: np.ndarray) -> np.ndarray:
    """``dG / dr``."""
    return -0.25j * WAVENUMBER * hankel1(1, WAVENUMBER * r)


def green_rr(r: np.ndarray) -> np.ndarray:
    """``d^2 G / dr^2``, from ``H0'' = -H0 + H1 / z``."""
    z = WAVENUMBER * r
    return 0.25j * WAVENUMBER**2 * (-hankel1(0, z) + hankel1(1, z) / z)


def monopole_kernel(nx: np.ndarray, ny: np.ndarray, r: np.ndarray) -> np.ndarray:
    del nx, ny
    return OMEGA / SOUND_SPEED**2 * green(r)


def dipole_kernel(nx: np.ndarray, ny: np.ndarray, r: np.ndarray) -> np.ndarray:
    del ny
    return green_r(r) * nx / SOUND_SPEED**2


def longitudinal_kernel(nx: np.ndarray, ny: np.ndarray, r: np.ndarray) -> np.ndarray:
    del ny
    return (nx * nx * (green_rr(r) - green_r(r) / r) + green_r(r) / r) / SOUND_SPEED**2


def lateral_kernel(nx: np.ndarray, ny: np.ndarray, r: np.ndarray) -> np.ndarray:
    return nx * ny * (green_rr(r) - green_r(r) / r) / SOUND_SPEED**2


Kernel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

LOBES = [(28, 0), (20, 0), (20, 20), (-20, 20), (0, 28)]
SOURCES: dict[str, tuple[MultipoleSourceType, Kernel]] = {
    "monopole": ("monopole", monopole_kernel),
    "dipole": ("dipole", dipole_kernel),
    "longitudinal_quadrupole": ("longitudinal_quadrupole", longitudinal_kernel),
    "lateral_quadrupole": ("lateral_quadrupole", lateral_kernel),
}


def analytic_amplitude(kernel: Kernel, dx: int, dy: int) -> float:
    """``|sum_x' s(x') K(x - x')|`` over the source's own discrete weights."""
    reach = np.arange(-8, 9)
    sx, sy = np.meshgrid(reach, reach, indexing="ij")
    weight = np.exp(-np.log(2.0) * (sx**2 + sy**2) / WIDTH**2)
    offset_x, offset_y = dx - sx, dy - sy
    r = np.hypot(offset_x, offset_y)
    kernel_values = kernel(offset_x / r, offset_y / r, r)
    return float(AMPLITUDE * abs((weight * kernel_values).sum()))


def measured_amplitude(density: np.ndarray, ix: int, iy: int) -> float:
    """The amplitude of the ``w`` component of ``rho' (t)`` over the last period."""
    return float(np.hypot(*harmonic_coefficients(density[:, ix, iy] - 1.0, OMEGA)))


@pytest.mark.parametrize("name", sorted(SOURCES))
@pytest.mark.parametrize("physics", sorted(PHYSICS))
def test_a_source_radiates_the_greens_function_pattern(physics: str, name: str) -> None:
    source_type, kernel = SOURCES[name]
    results = source_run(
        physics,
        sinusoidal_source(
            source_type,
            amplitude=AMPLITUDE,
            omega=OMEGA,
            width=WIDTH,
            direction=None if source_type == "monopole" else [1.0, 0.0],
        ),
        steps=STEPS,
    )

    density = results["density"][0, 0].double().numpy()
    lobes = [
        (
            measured_amplitude(density, CENTER + dx, CENTER + dy),
            analytic_amplitude(kernel, dx, dy),
        )
        for dx, dy in LOBES
    ]
    brightest = max(analytic for _, analytic in lobes)
    for (measured, analytic), (dx, dy) in zip(lobes, LOBES):
        if analytic < NULL_FRACTION * brightest:
            assert measured < NULL_FRACTION * brightest, (physics, name, dx, dy)
        else:
            assert measured == pytest.approx(analytic, rel=LOBE_TOLERANCE), (
                physics,
                name,
                dx,
                dy,
            )
