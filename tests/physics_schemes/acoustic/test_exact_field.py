# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic physics against the exact free-space field of the source it is given
(`neurde.reference.acoustic`, the reflectivity solution without a layer).

The multipole far-field test projects a harmonic source on the Green's function at a few
points; this follows a pulse through the whole transient, which fixes what a harmonic
amplitude cannot: that the physics injects the source in full (a solver without the
half-step source terms of [@Xiao2025, Eqs. 17-18] delivers ``(2 tau - 1) / (2 tau)`` of it, 1/51 at
``tau = 0.51``), and at which time. A record of a rollout is the field after ``i + 1`` steps, so
the exact field is taken at the same clock (`RECORD_OFFSET`). The physics' error against the
exact field is the lattice's: dispersion and viscosity, 1.5 % here at 29 points per wavelength
and falling with the square of the resolution.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
import torch
from neurde.reference.acoustic import Layer, LayeredHalfSpace, solve
from tests.support.acoustic_reference import (
    RECORD_OFFSET,
    acoustic_ricker_monopole,
    gaussian_monopole,
    ricker,
    viscous_monopole,
)
from tests.support.acoustic_standing_wave import SOUND_SPEED

GRID = 161
CENTER = GRID // 2
STEPS = 215
FREQUENCY = 0.02
AMPLITUDE = 1.0e-3
WIDTH = 2.0
OFFSETS = [(14, 0), (0, 20), (-15, 15), (10, -24)]
"""Receivers around the source, well inside the box: the first periodic image reaches them
after ``(GRID - r) / c_s`` steps, past the end of the pulse."""


RECEIVERS = [(CENTER + dx, CENTER + dy) for dx, dy in OFFSETS]


@cache
def measured_series() -> np.ndarray:
    """``rho' (t)`` of the physics at the receivers, as ``(steps, receivers)``."""
    density = acoustic_ricker_monopole(
        grid=GRID,
        steps=STEPS,
        frequency=FREQUENCY,
        amplitude=AMPLITUDE,
        width=WIDTH,
    )
    return np.stack([density[:, x, y] for x, y in RECEIVERS], axis=1)


def exact_series(shift: float) -> np.ndarray:
    """The same at the exact field of a source whose waveform is delayed by *shift*, at
    the clock of the records (record ``i`` is time ``i + 1``)."""
    wavelet, _ = ricker(FREQUENCY)
    return solve(
        LayeredHalfSpace(Layer(SOUND_SPEED, 1.0)),
        [
            gaussian_monopole(
                CENTER,
                lambda t: wavelet(t + RECORD_OFFSET - shift),
                amplitude=AMPLITUDE,
                width=WIDTH,
            )
        ],
        shape=(GRID, GRID),
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        receivers=RECEIVERS,
    ).receivers.numpy()


def relative_error(measured: np.ndarray, exact: np.ndarray) -> float:
    return float(np.linalg.norm(measured - exact) / np.linalg.norm(exact))


def test_the_physics_injects_its_source_in_full() -> None:
    measured, exact = measured_series(), exact_series(0.0)
    gain = float((measured * exact).sum() / (exact * exact).sum())
    assert abs(gain - 1.0) < 0.02
    assert relative_error(measured, exact) < 0.025


def test_the_physics_applies_a_source_at_its_own_time() -> None:
    """The fit to the exact field is several times worse for a source half a step early or
    late: the lattice's own error is 1.5 %, a half step is 6 to 9 %. (The half-step terms
    of [@Xiao2025, Eqs. 17-18] are at the level they describe; with the previous step's the source
    arrived ``1 / (2 tau)`` steps late, and the best fit was a whole step away.)"""
    measured = measured_series()
    error = relative_error(measured, exact_series(0.0))
    for shift in (-0.5, 0.5):
        assert relative_error(measured, exact_series(shift)) > 3.0 * error, shift


@pytest.mark.parametrize("tau", [0.505, 0.8, 1.5])
def test_a_driven_source_delivers_the_trapezoid_of_its_gain_at_every_time_scale(
    tau: float,
) -> None:
    """
    A periodic box keeps its mass, so what the density gains in a step is what the source
    delivered, whatever the waves do. Runtime control sets a source's gain for the step
    that follows, and the half-step terms of [@Xiao2025, Eqs. 17-18] belong to the level they are
    projected at: the record after step ``n`` has gained ``(g(n) + g(n + 1)) / 2`` of the
    source's total, the trapezoid, at every ``tau``. With the previous level's half steps
    it gained ``(3/2 - 1/(2 tau)) g(n) + (1/(2 tau) - 1/2) g(n - 1)``, a lag of
    ``1 / (2 tau)`` steps that grew toward the inviscid limit.
    """
    grid, steps = 64, 260
    density = acoustic_ricker_monopole(
        grid=grid,
        steps=steps,
        frequency=FREQUENCY,
        amplitude=AMPLITUDE,
        width=WIDTH,
        tau=tau,
    )
    gained = np.diff(density.sum(axis=(1, 2)))
    wavelet, _ = ricker(FREQUENCY)
    gain = wavelet(
        torch.arange(1, steps + 1, dtype=torch.float64)
    ).numpy()  # at clock 1..
    cells = np.arange(grid) - grid // 2
    profile = np.exp(
        -np.log(2.0) * (cells[:, None] ** 2 + cells[None, :] ** 2) / WIDTH**2
    )
    expected = AMPLITUDE * profile.sum() * 0.5 * (gain[:-1] + gain[1:])

    assert np.abs(gained - expected).max() < 1e-9 * np.abs(expected).max()


PAPER_GRID = 241
PAPER_STEPS = 300
PAPER_FREQUENCY = 0.0125
"""The 25 Hz of [@Xia2022] at its 0.5 ms step: 46 cells per wavelength."""


@cache
def paper_snapshot(tau: float) -> np.ndarray:
    """
    ``rho' (x, y)`` at the last step of the paper's homogeneous model, smaller.

    The model is that of [@Xia2022, Fig. 5].
    """
    return acoustic_ricker_monopole(
        grid=PAPER_GRID,
        steps=PAPER_STEPS,
        frequency=PAPER_FREQUENCY,
        amplitude=AMPLITUDE,
        width=WIDTH,
        tau=tau,
    )[-1]


@cache
def exact_snapshot(layer: Layer) -> np.ndarray:
    return (
        solve(
            LayeredHalfSpace(layer),
            viscous_monopole(
                PAPER_GRID // 2,
                PAPER_FREQUENCY,
                amplitude=AMPLITUDE,
                width=WIDTH,
                layer=layer,
                pressure=False,
            ),
            shape=(PAPER_GRID, PAPER_GRID),
            dx=1.0,
            dt=1.0,
            steps=PAPER_STEPS,
            frame_steps=[PAPER_STEPS - 1],
            lateral_period=PAPER_GRID,
        )
        .wavefields[0]
        .numpy()
    )


def paper_error(measured: np.ndarray, exact: np.ndarray) -> float:
    """The paper's measure: the largest difference of the snapshots over the largest
    value."""
    return float(np.abs(measured - exact).max() / np.abs(exact).max())


@pytest.mark.slow
@pytest.mark.parametrize("tau", [0.51, 0.8, 1.0])
def test_the_papers_homogeneous_model_follows_its_kelvin_voigt_field(
    tau: float,
) -> None:
    """
    The snapshot of [@Xia2022, Fig. 5] at ``tau = 0.51`` and ``0.80``, and at ``1.0``.

    ``Q`` is 636.6 and 21.2 for the first two. The snapshot is held against the exact
    field of the layer BGK relaxes into (``Layer.relaxing``), at the paper's metric. The
    error is the lattice's dispersion.
    """
    measured = paper_snapshot(tau)

    kelvin_voigt = exact_snapshot(Layer.relaxing(SOUND_SPEED, 1.0, tau))

    assert paper_error(measured, kelvin_voigt) < 0.04


@pytest.mark.parametrize("tau", [pytest.param(0.8, marks=pytest.mark.slow), 1.0])
def test_the_papers_losses_are_what_separates_it_from_the_acoustic_field(
    tau: float,
) -> None:
    """
    The lossless field is 30 to 45 % off at these relaxation times.

    The viscosity that the quality factor of [@Xia2022, Eq. 36] asks for is in the
    physics, not just allowed for.
    """
    measured = paper_snapshot(tau)

    kelvin_voigt = exact_snapshot(Layer.relaxing(SOUND_SPEED, 1.0, tau))
    lossless = exact_snapshot(Layer(SOUND_SPEED, 1.0))

    assert paper_error(measured, lossless) > 5.0 * paper_error(measured, kelvin_voigt)
