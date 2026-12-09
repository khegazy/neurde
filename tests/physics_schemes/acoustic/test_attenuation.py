# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic physics' attenuation against the quality factor of [@Xia2022].

The quality factor is ``Q = 1 / (4 pi f_m C_t (tau - 1/2))`` [@Xia2022, Eq. 36].

The paper reads it off the Kelvin-Voigt model that BGK relaxation recovers: a longitudinal
viscosity ``4/3 nu + nu_B = 2 nu`` ([@Xia2022, Eqs. 33-34], from the 3-D Chapman-Enskog
expansion) gives ``2 (tau - 1/2) = 1 / (omega Q)``. In two dimensions the longitudinal viscosity
of D2Q9 BGK is also ``2 nu``, so the same map holds; this measures that on the real physics.
A standing wave in a periodic box rings at ``omega = c_s k`` and decays at
``gamma = omega^2 (tau - 1/2)``, so ``Q = omega / (2 gamma)`` against ``1 / (2 omega (tau -
1/2))``. The map is for one frequency (``Q`` falls as ``1/omega``), and the lattice's own
dispersion moves it by 0.1 % at 46 cells per wavelength, the 25 Hz wave of the paper's
layered models, and 0.4 % at 24.
"""

from __future__ import annotations

import math

import pytest
from tests.support.acoustic_standing_wave import SOUND_SPEED, standing_wave

PAPER_CELLS = 46
"""Cells per wavelength of the paper's 25 Hz wave: ``c_s / (f_m C_t) = 0.5774 /
0.0125``."""


def quality_factor_of_eq_36(omega: float, tau: float) -> float:
    """``1 / (4 pi f (tau - 1/2))`` with ``f = omega / (2 pi)`` cycles per step."""
    return 1.0 / (2.0 * omega * (tau - 0.5))


@pytest.mark.parametrize(
    ("cells", "tau", "rel"),
    [
        pytest.param(PAPER_CELLS, 0.51, 3e-3, id="tau-0.51-Q-634"),
        pytest.param(PAPER_CELLS, 0.6, 3e-3, id="tau-0.6-Q-63"),
        pytest.param(PAPER_CELLS, 1.0, 3e-3, id="tau-1.0-Q-13"),
        pytest.param(PAPER_CELLS, 1.5, 3e-3, id="tau-1.5-Q-6"),
        pytest.param(24, 0.6, 8e-3, id="24-cells-per-wavelength"),
        pytest.param(92, 0.6, 3e-3, id="92-cells-per-wavelength"),
    ],
)
def test_a_standing_wave_decays_at_the_quality_factor_of_eq_36(
    cells: int, tau: float, rel: float
) -> None:
    omega_at_c_s = SOUND_SPEED * 2 * math.pi / cells
    steps = min(3000, round(2.0 / (omega_at_c_s**2 * (tau - 0.5))))

    wave = standing_wave(cells=cells, tau=tau, steps=max(steps, 600))

    assert wave.quality_factor == pytest.approx(
        quality_factor_of_eq_36(wave.omega, tau), rel=rel
    )


@pytest.mark.parametrize(("tau", "quality_factor"), [(1.0, 12.7), (0.6, 63.7)])
def test_the_relaxation_times_of_the_papers_layers_give_its_quality_factors(
    tau: float, quality_factor: float
) -> None:
    """The layered models of the paper take ``tau = 1.0`` and ``0.6`` for ``Q = 12.7``
    and ``63.7`` at ``f_m = 25 Hz`` with ``C_t = 0.5 ms``: 0.0125 cycles per step."""
    cells = PAPER_CELLS
    steps = round(2.0 / ((SOUND_SPEED * 2 * math.pi / cells) ** 2 * (tau - 0.5)))

    wave = standing_wave(cells=cells, tau=tau, steps=max(steps, 600))

    assert wave.quality_factor == pytest.approx(quality_factor, rel=1e-2)


@pytest.mark.parametrize("cells", [PAPER_CELLS, 92])
def test_a_standing_wave_rings_at_the_lattice_sound_speed(cells: int) -> None:
    wave = standing_wave(cells=cells, tau=0.6, steps=800)

    assert wave.omega == pytest.approx(SOUND_SPEED * 2 * math.pi / cells, rel=2e-3)
