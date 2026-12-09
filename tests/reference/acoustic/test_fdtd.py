# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-difference Kelvin-Voigt solver (`neurde/reference/acoustic/fdtd.py`) against
the exact field (`neurde.reference.acoustic`): the second-order "FDM" an LBM paper
compares with, shown to be one before a medium with no exact field is compared with it.

The exact field is the truth; what the solver may differ from it by is its own dispersion (a
second-order scheme: about 2 % at the paper's 46 cells per wavelength, four times that at half
the resolution) and nothing from its loss, which is the point of it.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import pytest
import torch
from neurde.reference.acoustic import (
    FdtdField,
    Interface,
    Layer,
    LayeredHalfSpace,
    fdtd,
    solve,
    stable_substeps,
)
from tests.support.acoustic_reference import gaussian_monopole, point, ricker
from tests.support.acoustic_standing_wave import SOUND_SPEED

AMPLITUDE = 1.0e-3
WIDTH = 2.0
PAPER_FREQUENCY = 0.0125
"""The 25 Hz of [@Xia2022] at its 0.5 ms step: 46 cells per wavelength."""

SQUARE = (401, 401)
CENTER = (200, 200)
LOSSLESS = LayeredHalfSpace(Layer(SOUND_SPEED, 1.0))
KELVIN_VOIGT = LayeredHalfSpace(Layer.relaxing(SOUND_SPEED, 1.0, 0.8))
LAYERED = LayeredHalfSpace(
    Layer.relaxing(SOUND_SPEED, 1.0, 1.0),
    Interface(139.5, Layer.relaxing(2.0 * SOUND_SPEED, 1.0, 0.6)),
)
"""The paper's layered model in lattice units: ``n = 1`` over ``n = 2``, ``tau = 1.0`` over
0.6 (``Q = 12.7`` and 63.7 at 25 Hz), the interface between cells 139 and 140."""
LAYERED_SHAPE = (321, 241)
LAYERED_SOURCE = (80, 120)


def source(medium: LayeredHalfSpace, frequency: float, at: tuple[int, int]):
    wavelet, _ = ricker(frequency)
    return gaussian_monopole(
        at[0],
        wavelet,
        amplitude=AMPLITUDE,
        width=WIDTH,
        reach=12,
        lateral=at[1],
        layer=medium.top,
    )


def finite_difference(
    medium: LayeredHalfSpace,
    shape: tuple[int, int],
    at: tuple[int, int],
    frequency: float,
    frames: list[int],
    **options: Any,
) -> FdtdField:
    speed, viscosity = medium.rasterize(shape)
    return fdtd(
        speed,
        viscosity,
        source(medium, frequency, at),
        steps=max(frames),
        frame_steps=frames,
        **options,
    )


@cache
def exact_pressure(
    medium: LayeredHalfSpace,
    shape: tuple[int, int],
    at: tuple[int, int],
    frequency: float,
    step: int,
) -> torch.Tensor:
    return solve(
        medium,
        [source(medium, frequency, at)],
        shape=shape,
        dx=1.0,
        dt=1.0,
        steps=step + 1,
        frame_steps=[step],
    ).wavefields[0]


def paper_error(measured: torch.Tensor, exact: torch.Tensor) -> float:
    """The paper's measure: the largest difference over the largest exact value."""
    return float((measured - exact).abs().max() / exact.abs().max())


@pytest.mark.slow
def test_a_lossless_field_differs_from_the_exact_one_by_the_dispersion_of_a_second_order_scheme() -> (
    None
):
    field = finite_difference(LOSSLESS, SQUARE, CENTER, PAPER_FREQUENCY, [330])

    exact = exact_pressure(LOSSLESS, SQUARE, CENTER, PAPER_FREQUENCY, 330)
    assert paper_error(field.pressure[0], exact) == pytest.approx(0.02, abs=0.005)


@pytest.mark.slow
def test_halving_the_cells_per_wavelength_costs_the_error_of_a_second_order_scheme() -> (
    None
):
    """
    The same wave a half the wavelengths away, at twice the frequency and half the time:

    the error goes as ``(dx / lambda)^2``, a factor of four.
    """
    errors = []
    for frequency, step in ((PAPER_FREQUENCY, 330), (2.0 * PAPER_FREQUENCY, 165)):
        field = finite_difference(LOSSLESS, SQUARE, CENTER, frequency, [step])
        exact = exact_pressure(LOSSLESS, SQUARE, CENTER, frequency, step)
        errors.append(paper_error(field.pressure[0], exact))

    assert errors[1] / errors[0] == pytest.approx(4.0, rel=0.25)


@pytest.mark.slow
def test_a_kelvin_voigt_field_is_the_exact_one_and_not_the_lossless_one() -> None:
    """At the paper's ``tau = 0.8`` (``Q = 21``) the loss changes the field by half; the
    solver follows it to its dispersion."""
    field = finite_difference(KELVIN_VOIGT, SQUARE, CENTER, PAPER_FREQUENCY, [330])

    exact = exact_pressure(KELVIN_VOIGT, SQUARE, CENTER, PAPER_FREQUENCY, 330)
    lossless = exact_pressure(LOSSLESS, SQUARE, CENTER, PAPER_FREQUENCY, 330)
    assert paper_error(field.pressure[0], exact) < 0.015
    assert paper_error(lossless, exact) > 0.4


def test_a_layered_kelvin_voigt_field_is_the_exact_one_across_the_interface() -> None:
    """The reflected and the transmitted wave, each in a layer of its own quality
    factor."""
    field = finite_difference(
        LAYERED, LAYERED_SHAPE, LAYERED_SOURCE, PAPER_FREQUENCY, [200]
    )

    exact = exact_pressure(LAYERED, LAYERED_SHAPE, LAYERED_SOURCE, PAPER_FREQUENCY, 200)
    assert paper_error(field.pressure[0], exact) < 0.01


def test_the_same_wave_in_si_units_is_the_lattice_one() -> None:
    """Cells of 0.5 m and steps of 0.5 ms, the layers' speeds in m/s and viscosities in
    m^2/s, a 25 Hz wavelet, on the same substeps (the paper's layers sit on the edge
    between four and five, which roundoff would choose between): the lattice field times
    ``dx^2 / dt`` (the mass-rate source and the ``c^2`` of its weights carry the units),
    to roundoff."""
    dx, dt = 0.5, 5.0e-4
    scale = dx / dt
    in_si = LayeredHalfSpace(
        Layer.relaxing(SOUND_SPEED * scale, 1.0, 1.0, dt),
        Interface(139.5, Layer.relaxing(2.0 * SOUND_SPEED * scale, 1.0, 0.6, dt)),
    )

    lattice = finite_difference(
        LAYERED, LAYERED_SHAPE, LAYERED_SOURCE, PAPER_FREQUENCY, [100], substeps=5
    )
    physical = finite_difference(
        in_si,
        LAYERED_SHAPE,
        LAYERED_SOURCE,
        PAPER_FREQUENCY / dt,
        [100],
        dx=dx,
        dt=dt,
        substeps=5,
    )

    assert paper_error(physical.pressure / (dx**2 / dt), lattice.pressure) < 1.0e-10
    assert paper_error(physical.stress / (dx**2 / dt), lattice.stress) < 1.0e-10


def test_the_pressure_is_the_stress_less_its_relaxation() -> None:
    """``P = p + tau_r p_t`` with ``tau_r = eta / c^2`` of the layer, which differs
    across the interface; and with no viscosity the two are one field."""
    frames = [199, 200, 201]
    field = finite_difference(
        LAYERED, LAYERED_SHAPE, LAYERED_SOURCE, PAPER_FREQUENCY, frames
    )
    speed, viscosity = LAYERED.rasterize(LAYERED_SHAPE)
    pressure_rate = (field.pressure[2] - field.pressure[0]) / 2.0

    rebuilt = field.pressure[1] + viscosity / speed**2 * pressure_rate
    assert paper_error(rebuilt, field.stress[1]) < 2.0e-3
    assert paper_error(field.pressure[1], field.stress[1]) > 0.05

    lossless = finite_difference(LOSSLESS, (81, 81), (40, 40), 0.05, [60])
    assert torch.equal(lossless.pressure, lossless.stress)


def test_one_substep_is_unstable_where_the_chosen_ones_are_not() -> None:
    """``a + 2 b <= 4`` for the leapfrog step with a lagged viscous term: a viscosity of
    0.8 at the lattice sound speed breaks one step per ``dt`` and is held by
    `stable_substeps`."""
    shape = (41, 41)
    speed = torch.full(shape, SOUND_SPEED, dtype=torch.float64)
    viscosity = torch.full(shape, 0.8, dtype=torch.float64)
    emitter = source(LOSSLESS, 0.05, (20, 20))
    chosen = stable_substeps(speed, viscosity, dx=1.0, dt=1.0)

    held = fdtd(speed, viscosity, emitter, steps=80, frame_steps=[80])
    broken = fdtd(speed, viscosity, emitter, steps=80, frame_steps=[80], substeps=1)

    assert chosen > 1
    assert held.stress.abs().max() < 1.0
    assert broken.stress.abs().max() > 1.0e6


def test_a_sponge_absorbs_the_wave_a_wall_would_return() -> None:
    """A pulse in a small box, long after it has met the edges: with 30 cells of sponge
    almost nothing is left, with none the wall has returned it."""
    walls = finite_difference(LOSSLESS, (161, 161), (80, 80), 0.05, [400])
    absorbed = finite_difference(LOSSLESS, (161, 161), (80, 80), 0.05, [400], sponge=30)

    assert absorbed.pressure.abs().max() < 0.02 * walls.pressure.abs().max()


def test_an_emitter_must_be_a_monopole_on_nodes_and_its_frames_within_the_run() -> None:
    speed, viscosity = LOSSLESS.rasterize((41, 41))
    wavelet, _ = ricker(0.05)
    run: dict[str, Any] = {"steps": 10, "frame_steps": [10]}

    with pytest.raises(ValueError, match="monopole"):
        fdtd(
            speed,
            viscosity,
            point(20, 20, wavelet, direction=(1.0, 0.0)),
            **run,
        )
    with pytest.raises(ValueError, match="integer"):
        fdtd(speed, viscosity, point(20.5, 20, wavelet), **run)
    with pytest.raises(ValueError, match="frame_steps"):
        fdtd(speed, viscosity, point(20, 20, wavelet), steps=10, frame_steps=[11])
