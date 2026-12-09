# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exact layered-half-space acoustic field against closed forms
(`neurde/reference/acoustic`).

Each test has an answer that does not come from a second numerical solver:

* in free space, the time-domain two-dimensional Green's function
  ``G = H(ct - r) / (2 pi c sqrt(c^2 t^2 - r^2))``, which ``r = (r/c) cosh s`` turns into the
  smooth integral ``p = 1 / (2 pi c^2) int_0^{acosh(ct/r)} S(t - (r/c) cosh s) ds``;
* a row of emitters across a periodic strip, which is a plane wave and a one-dimensional
  problem: ``p = (w dx / 2c) Q(t - |z - z0| / c)``, reflected by an interface with
  ``R = (Z_b - Z_t) / (Z_b + Z_t)`` and by a wall with its own coefficient, as a sum over image
  sources;
* a wall, and an interface to a half-space of infinite or vanishing density, as the image of
  the source with ``R = +-1``;
* a Kelvin-Voigt layer, where the same plane wave is a product in the frequency domain
  (``p = S / (2 c_eff) exp(i k |z - z0|)``, ``k = omega / c_eff``, ``c_eff^2 = c^2 - i omega
  eta``, and the interface reflection ``(rho_b k_t - rho_t k_b) / (rho_b k_t + rho_t k_b)``),
  and whose decay is the quality factor of the paper's Eq. 36.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pytest
import torch
from neurde.reference.acoustic import (
    Emitter,
    Interface,
    Layer,
    LayeredHalfSpace,
    Wall,
    normal_incidence_coefficients,
    solve,
)
from tests.support.acoustic_reference import (
    gaussian_monopole,
    point,
    ricker,
    row,
)

SOUND_SPEED = 0.5
TOP = Layer(SOUND_SPEED, 1.0)
BOTTOM = Layer(0.4, 2.5)
"""The impedance ratio ``Z_b / Z_t = 2``: ``R = 1/3``, ``T = 4/3``."""
STEPS = 400


def free_space_integral(
    kernel: Callable[[np.ndarray, np.ndarray], np.ndarray],
    c: float,
    r: float,
    times: np.ndarray,
) -> np.ndarray:
    """``int_0^{acosh(ct/r)} kernel(t - (r/c) cosh s) ds`` at each time, by Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(600)
    out = np.zeros_like(times, dtype=np.float64)
    for index, t in enumerate(times):
        if c * t <= r:
            continue
        upper = math.acosh(c * t / r)
        s = 0.5 * upper * (nodes + 1.0)
        out[index] = 0.5 * upper * (weights * kernel(t - r / c * np.cosh(s), s)).sum()
    return out


def relative_error(got: torch.Tensor, expected: np.ndarray) -> float:
    """The error's norm over the norm of the signal (of the strongest receiver, for
    several: one whose field the geometry nulls has no scale of its own)."""
    difference = got.numpy() - expected
    scale = np.linalg.norm(expected.reshape(expected.shape[0], -1), axis=0).max()
    return float(np.linalg.norm(difference) / scale)


MONOPOLE_RECEIVERS = [(52, 40), (49, 52), (20, 61), (62, 25)]
"""Away from the source's depth: at its own depth the lateral grid, which a point
source's field needs up to ``k = infinity``, shows (1e-3)."""


def test_a_monopole_in_free_space_follows_the_two_dimensional_greens_function() -> None:
    wavelet, rate = ricker(0.03)
    field = solve(
        LayeredHalfSpace(TOP),
        [point(40, 40, wavelet)],
        shape=(80, 80),
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        receivers=MONOPOLE_RECEIVERS,
    )
    times = np.arange(STEPS, dtype=np.float64)
    expected = []
    for depth, lateral in MONOPOLE_RECEIVERS:
        r = math.hypot(depth - 40, lateral - 40)
        expected.append(
            free_space_integral(
                lambda t, s: rate(torch.from_numpy(t)).numpy(), SOUND_SPEED, r, times
            )
            / (2 * math.pi * SOUND_SPEED**2)
        )
    assert relative_error(field.receivers, np.stack(expected, axis=1)) < 1e-6


@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0), (0.6, 0.8)])
def test_a_dipole_in_free_space_is_minus_the_gradient_of_the_monopole_field(
    direction: tuple[float, float],
) -> None:
    """
    ``S = -d .

    grad(delta) F(t)`` radiates ``-(d . r_hat) dp/dr`` of the field of
    ``S = F(t) delta``; the upper limit of the integral contributes nothing, ``F(0) = 0``.
    """
    wavelet, rate = ricker(0.03)
    field = solve(
        LayeredHalfSpace(TOP),
        [point(40, 40, wavelet, direction=direction)],
        shape=(80, 80),
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        receivers=MONOPOLE_RECEIVERS,
    )
    times = np.arange(STEPS, dtype=np.float64)
    expected = []
    for depth, lateral in MONOPOLE_RECEIVERS:
        offset = np.array([depth - 40.0, lateral - 40.0])
        r = float(np.hypot(*offset))
        along = float(offset @ np.array(direction)) / r
        radial = free_space_integral(
            lambda t, s: (
                rate(torch.from_numpy(t)).numpy() * (-np.cosh(s) / SOUND_SPEED)
            ),
            SOUND_SPEED,
            r,
            times,
        ) / (2 * math.pi * SOUND_SPEED**2)
        expected.append(-along * radial)
    assert relative_error(field.receivers, np.stack(expected, axis=1)) < 1e-6


def test_a_cloud_of_nodes_is_the_sum_of_the_fields_of_its_points() -> None:
    """A Gaussian profile on the lattice against the sum of the exact fields of its
    nodes, with a receiver at the cloud's own depth, where one point source's lateral
    band limit shows (``1e-3``) and a cloud's does not."""
    wavelet, rate = ricker(0.03)
    cloud = gaussian_monopole(40, wavelet, amplitude=1.0, width=1.5, reach=5)
    receiver = (40, 56)
    field = solve(
        LayeredHalfSpace(TOP),
        [cloud],
        shape=(80, 80),
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        receivers=[receiver],
    )
    times = np.arange(STEPS, dtype=np.float64)
    expected = np.zeros(STEPS)
    for depth, lateral, weight in zip(
        cloud.depth.tolist(), cloud.lateral.tolist(), cloud.weight.tolist()
    ):
        r = math.hypot(receiver[0] - depth, receiver[1] - lateral)
        expected += (
            weight
            * free_space_integral(
                lambda t, s: rate(torch.from_numpy(t)).numpy(), SOUND_SPEED, r, times
            )
            / (2 * math.pi * SOUND_SPEED**2)
        )
    assert relative_error(field.receivers, expected[:, None]) < 1e-6


PERIOD = 8
PLANE_FREQUENCY = 0.06
PLANE_STEPS = 420
PLANE_NODES = 160
SOURCE_DEPTH = 30
TOP_PROBE = 80
INTERFACE_DEPTH = 100
BOTTOM_PROBE = 120


def plane_field(
    medium: LayeredHalfSpace,
    receivers: Sequence[tuple[int, int]],
    depth: int = SOURCE_DEPTH,
) -> torch.Tensor:
    wavelet, _ = ricker(PLANE_FREQUENCY)
    return solve(
        medium,
        [row(depth, PERIOD, wavelet)],
        shape=(PLANE_NODES, PERIOD),
        dx=1.0,
        dt=1.0,
        steps=PLANE_STEPS,
        receivers=receivers,
        lateral_period=PERIOD,
    ).receivers


def plane_wave(arrivals: Sequence[tuple[float, float]]) -> np.ndarray:
    """``(w dx / 2c) sum coefficient * Q(t - delay)`` over ``(coefficient, delay)``."""
    wavelet, _ = ricker(PLANE_FREQUENCY)
    times = torch.arange(PLANE_STEPS, dtype=torch.float64)
    total = torch.zeros(PLANE_STEPS, dtype=torch.float64)
    for coefficient, delay in arrivals:
        total += coefficient * wavelet(times - delay)
    return total.numpy() / (2 * SOUND_SPEED)


def test_a_plane_pulse_is_reflected_and_transmitted_with_the_impedance_coefficients() -> (
    None
):
    reflection, transmission = normal_incidence_coefficients(TOP, BOTTOM)
    assert reflection == pytest.approx(1 / 3)
    assert transmission == pytest.approx(4 / 3)
    series = plane_field(
        LayeredHalfSpace(TOP, Interface(INTERFACE_DEPTH, BOTTOM)),
        [(TOP_PROBE, 3), (BOTTOM_PROBE, 3)],
    )
    to_interface = (INTERFACE_DEPTH - SOURCE_DEPTH) / TOP.sound_speed
    in_top = plane_wave(
        [
            (1.0, (TOP_PROBE - SOURCE_DEPTH) / TOP.sound_speed),
            (
                reflection,
                to_interface + (INTERFACE_DEPTH - TOP_PROBE) / TOP.sound_speed,
            ),
        ]
    )
    in_bottom = plane_wave(
        [
            (
                transmission,
                to_interface + (BOTTOM_PROBE - INTERFACE_DEPTH) / BOTTOM.sound_speed,
            )
        ]
    )
    assert relative_error(series[:, 0], in_top) < 1e-9
    assert relative_error(series[:, 1], in_bottom) < 1e-9


def test_the_pressure_reflected_and_transmitted_carry_the_energy_of_the_incident() -> (
    None
):
    reflection, transmission = normal_incidence_coefficients(TOP, BOTTOM)
    assert reflection**2 + transmission**2 * TOP.impedance / BOTTOM.impedance == (
        pytest.approx(1.0)
    )


def image_arrivals(
    source: float,
    probe: float,
    *,
    wall: float,
    wall_reflection: float,
    interface: float,
    interface_reflection: float,
    reflections: int,
) -> list[tuple[float, float]]:
    """``(coefficient, delay)`` of every path that reflects up to *reflections* times
    between the wall and the interface, as the images of the source in two parallel
    mirrors."""
    arrivals = [(1.0, abs(probe - source) / SOUND_SPEED)]
    frontier = [(source, 1.0, "none")]
    for _ in range(reflections):
        grown = []
        for position, coefficient, last in frontier:
            if last != "wall":
                grown.append(
                    (2 * wall - position, coefficient * wall_reflection, "wall")
                )
            if last != "interface":
                grown.append(
                    (
                        2 * interface - position,
                        coefficient * interface_reflection,
                        "interface",
                    )
                )
        arrivals += [
            (coefficient, abs(probe - position) / SOUND_SPEED)
            for position, coefficient, _ in grown
        ]
        frontier = grown
    return arrivals


def test_a_wall_and_an_interface_trap_a_plane_pulse_in_the_series_of_their_images() -> (
    None
):
    """The geometric series ``1 / (1 - R_w R_i E^2)`` of the reverberations, against the
    images of the source in the two mirrors."""
    wall_reflection = -0.6
    reflection, _ = normal_incidence_coefficients(TOP, BOTTOM)
    wall_depth, interface_depth, source, probe = -0.5, 60, 20, 40
    wavelet, _ = ricker(PLANE_FREQUENCY)
    series = solve(
        LayeredHalfSpace(
            TOP, Interface(interface_depth, BOTTOM), Wall(wall_depth, wall_reflection)
        ),
        [row(source, PERIOD, wavelet)],
        shape=(PLANE_NODES, PERIOD),
        dx=1.0,
        dt=1.0,
        steps=PLANE_STEPS,
        receivers=[(probe, 3)],
        lateral_period=PERIOD,
    ).receivers
    expected = plane_wave(
        image_arrivals(
            source,
            probe,
            wall=wall_depth,
            wall_reflection=wall_reflection,
            interface=interface_depth,
            interface_reflection=reflection,
            reflections=6,
        )
    )
    assert relative_error(series[:, 0], expected) < 1e-9


def test_a_wall_alone_returns_the_pulse_with_its_coefficient() -> None:
    series = plane_field(
        LayeredHalfSpace(TOP, wall=Wall(-0.5, 0.7)), [(TOP_PROBE, 3)], depth=20
    )
    expected = plane_wave(
        [
            (1.0, (TOP_PROBE - 20) / SOUND_SPEED),
            (0.7, (20 + 0.5 + TOP_PROBE + 0.5) / SOUND_SPEED),
        ]
    )
    assert relative_error(series[:, 0], expected) < 1e-9


GRID = (80, 80)
FRAMES = [120, 250, 399]
OBLIQUE_RECEIVERS = [(25, 40), (35, 52), (44, 20), (46, 60), (30, 41), (12, 45)]


def point_series(medium: LayeredHalfSpace, emitters: Sequence[Emitter]) -> torch.Tensor:
    return solve(
        medium,
        emitters,
        shape=GRID,
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        receivers=OBLIQUE_RECEIVERS,
    ).receivers


@pytest.mark.parametrize("reflection", [1.0, -1.0, 0.5])
@pytest.mark.parametrize("direction", [None, (0.6, 0.8)])
def test_a_wall_is_the_image_of_the_source_at_any_angle(
    reflection: float, direction: tuple[float, float] | None
) -> None:
    """An image of a dipole has its force's normal component reversed."""
    wavelet, _ = ricker(0.03)
    wall = -0.5
    source = (15.0, 30.0)
    mirrored = None if direction is None else (-direction[0], direction[1])
    with_wall = point_series(
        LayeredHalfSpace(TOP, wall=Wall(wall, reflection)),
        [point(*source, wavelet, direction=direction)],
    )
    with_image = point_series(
        LayeredHalfSpace(TOP),
        [
            point(*source, wavelet, direction=direction),
            point(
                2 * wall - source[0],
                source[1],
                wavelet,
                weight=reflection,
                direction=mirrored,
            ),
        ],
    )
    torch.testing.assert_close(
        with_wall, with_image, rtol=0, atol=1e-12 * float(with_image.abs().max())
    )


@pytest.mark.parametrize("density_ratio, reflection", [(1.0e9, 1.0), (1.0e-9, -1.0)])
def test_an_interface_to_a_stiff_or_a_soft_half_space_is_a_wall_at_any_angle(
    density_ratio: float, reflection: float
) -> None:
    """``R = (rho_b k_t - rho_t k_b) / (rho_b k_t + rho_t k_b)`` tends to ``+-1`` for any
    ``k_b`` as ``rho_b / rho_t`` does."""
    wavelet, _ = ricker(0.03)
    interface = 50.0
    source = (30.0, 40.0)
    bottom = Layer(0.3, TOP.density * density_ratio)
    with_interface = point_series(
        LayeredHalfSpace(TOP, Interface(interface, bottom)),
        [point(*source, wavelet)],
    )
    with_image = point_series(
        LayeredHalfSpace(TOP),
        [
            point(*source, wavelet),
            point(2 * interface - source[0], source[1], wavelet, weight=reflection),
        ],
    )
    torch.testing.assert_close(
        with_interface, with_image, rtol=0, atol=1e-7 * float(with_image.abs().max())
    )


def test_an_interface_between_identical_layers_changes_nothing() -> None:
    wavelet, _ = ricker(0.03)
    emitter = point(30.0, 40.0, wavelet)
    free = solve(
        LayeredHalfSpace(TOP),
        [emitter],
        shape=GRID,
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        frame_steps=FRAMES,
    )
    matched = solve(
        LayeredHalfSpace(TOP, Interface(50.0, Layer(TOP.sound_speed, TOP.density))),
        [emitter],
        shape=GRID,
        dx=1.0,
        dt=1.0,
        steps=STEPS,
        frame_steps=FRAMES,
    )
    torch.testing.assert_close(matched.wavefields, free.wavefields, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "medium, depth, message",
    [
        pytest.param(
            LayeredHalfSpace(TOP, Interface(50.0, BOTTOM)),
            55.0,
            "source is not above the interface",
            id="below_interface",
        ),
        pytest.param(
            LayeredHalfSpace(TOP, wall=Wall(0.0, 1.0)),
            -1.0,
            "source is above the wall",
            id="above_wall",
        ),
        pytest.param(
            LayeredHalfSpace(TOP, wall=Wall(2.0, 1.0)),
            5.0,
            "grid must lie below the wall",
            id="wall_inside_the_grid",
        ),
    ],
)
def test_a_source_and_the_grid_must_lie_between_the_wall_and_the_interface(
    medium: LayeredHalfSpace, depth: float, message: str
) -> None:
    wavelet, _ = ricker(0.03)
    with pytest.raises(ValueError, match=message):
        solve(
            medium,
            [point(depth, 10.0, wavelet)],
            shape=(80, 40),
            dx=1.0,
            dt=1.0,
            steps=50,
        )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: Layer(0.0, 1.0), id="no_sound_speed"),
        pytest.param(lambda: Layer(0.5, -1.0), id="negative_density"),
        pytest.param(lambda: Wall(0.0, 1.5), id="wall_that_amplifies"),
        pytest.param(
            lambda: LayeredHalfSpace(TOP, Interface(5.0, BOTTOM), Wall(5.0, 1.0)),
            id="interface_on_the_wall",
        ),
    ],
)
def test_a_medium_that_is_not_physical_is_refused(
    build: Callable[[], object],
) -> None:
    with pytest.raises(ValueError):
        build()


def test_an_interface_that_is_not_deeper_than_the_wall_says_what_is_wrong() -> None:
    with pytest.raises(ValueError, match="not deeper than the wall"):
        LayeredHalfSpace(TOP, Interface(5.0, BOTTOM), Wall(5.0, 1.0))


LOSSY_FREQUENCY = 0.0125
"""The 25 Hz dominant frequency of the paper's layered models at its 0.5 ms step."""
LOSSY_STEPS = 1400
LOSSY_FFT = 16000
"""Samples of the closed form's transform: ``LOSSY_FREQUENCY * LOSSY_FFT`` is a whole
bin."""
LOSSY_TOP = Layer.relaxing(2000 / math.sqrt(3) * 0.5e-3, 1.0, tau=1.0)
LOSSY_BOTTOM = Layer.relaxing(4000 / math.sqrt(3) * 0.5e-3, 1.0, tau=0.6)
"""The paper's two layers in lattice units (1155 and 2310 m/s over 1 m cells at 0.5 ms),
``Q = 12.73`` and ``63.66`` at the dominant frequency."""


def lossy_series(
    medium: LayeredHalfSpace, receivers: Sequence[tuple[int, int]]
) -> torch.Tensor:
    wavelet, _ = ricker(LOSSY_FREQUENCY)
    return solve(
        medium,
        [row(SOURCE_DEPTH, PERIOD, wavelet)],
        shape=(PLANE_NODES, PERIOD),
        dx=1.0,
        dt=1.0,
        steps=LOSSY_STEPS,
        receivers=receivers,
        lateral_period=PERIOD,
    ).receivers


def lossy_plane_wave(
    probes: Sequence[int], top: Layer, bottom: Layer | None = None
) -> np.ndarray:
    """
    The plane pulse of `lossy_series` at each depth of *probes* as a product in the.

    frequency domain: ``p = S / (2 c_eff) (e^{i k |z - z0|} + R e^{i k (2 z_i - z_0 - z)})``
    in the top layer and ``S / (2 c_eff) (1 + R) e^{i k_t (z_i - z_0) + i k_b (z - z_i)}``
    below the interface.
    """
    wavelet, _ = ricker(LOSSY_FREQUENCY)
    times = torch.arange(LOSSY_FFT, dtype=torch.float64)
    spectrum = np.fft.rfft(wavelet(times).numpy())
    omega = 2.0 * np.pi * np.arange(spectrum.size) / LOSSY_FFT

    def speed(layer: Layer) -> np.ndarray:
        return np.sqrt(layer.sound_speed**2 - 1j * omega * layer.longitudinal_viscosity)

    speed_top = speed(top)
    k_top = omega / speed_top
    if bottom is None:
        # No interface: nothing below the top layer is read.
        speed_bottom = speed_top
        reflection = np.zeros_like(speed_top)
    else:
        speed_bottom = speed(bottom)
        # (rho_b k_t - rho_t k_b) / (rho_b k_t + rho_t k_b), finite at omega = 0
        reflection = (bottom.density / speed_top - top.density / speed_bottom) / (
            bottom.density / speed_top + top.density / speed_bottom
        )
    k_bottom = omega / speed_bottom
    out = []
    for z in probes:
        if bottom is None or z < INTERFACE_DEPTH:
            field = np.exp(1j * k_top * abs(z - SOURCE_DEPTH))
            if bottom is not None:
                field = field + reflection * np.exp(
                    1j * k_top * (2 * INTERFACE_DEPTH - SOURCE_DEPTH - z)
                )
        else:
            # The stress P = c_eff^2 rho' is continuous, the pressure p = c^2 rho' is what
            # is returned: p = P / g with g = c_eff^2 / c^2 in each layer.
            g_top = speed_top**2 / top.sound_speed**2
            g_bottom = speed_bottom**2 / bottom.sound_speed**2
            field = (
                (1.0 + reflection)
                * (g_top / g_bottom)
                * np.exp(1j * k_top * (INTERFACE_DEPTH - SOURCE_DEPTH))
                * np.exp(1j * k_bottom * (z - INTERFACE_DEPTH))
            )
        # numpy's transform is exp(-i omega t): the physical (exp(+i k z - i omega t))
        # transfer function enters conjugated.
        transfer = np.conj(field / (2.0 * speed_top))
        out.append(np.fft.irfft(spectrum * transfer, n=LOSSY_FFT))
    return np.stack(out, axis=1)[:LOSSY_STEPS]


def test_a_plane_pulse_in_a_kelvin_voigt_layer_is_the_product_of_its_spectrum_and_the_complex_wave() -> (
    None
):
    probes = [60, 140]
    series = lossy_series(LayeredHalfSpace(LOSSY_TOP), [(z, 3) for z in probes])
    assert relative_error(series, lossy_plane_wave(probes, LOSSY_TOP)) < 1e-6


def test_a_plane_pulse_across_an_interface_of_two_kelvin_voigt_layers_uses_their_complex_wavenumbers() -> (
    None
):
    probes = [80, 140]
    series = lossy_series(
        LayeredHalfSpace(LOSSY_TOP, Interface(INTERFACE_DEPTH, LOSSY_BOTTOM)),
        [(z, 3) for z in probes],
    )
    expected = lossy_plane_wave(probes, LOSSY_TOP, LOSSY_BOTTOM)
    assert relative_error(series, expected) < 1e-6
    # The loss and the speed both matter at this interface: a lossless bottom is far off.
    lossless = lossy_plane_wave(
        probes,
        LOSSY_TOP,
        Layer(LOSSY_BOTTOM.sound_speed, LOSSY_BOTTOM.density),
    )
    assert relative_error(series, lossless) > 1e-2


def test_a_kelvin_voigt_layer_decays_at_the_quality_factor_of_eq_36() -> None:
    """The amplitude at the dominant frequency falls by ``exp(-omega dz / (2 c Q))`` between
    two depths, ``Q = 1 / (4 pi f dt (tau - 1/2))`` (the exact decay differs by ``1/Q^2``)."""
    tau = 0.6
    layer = Layer.relaxing(LOSSY_TOP.sound_speed, 1.0, tau)
    near, far = 60, 150
    series = lossy_series(LayeredHalfSpace(layer), [(near, 3), (far, 3)]).numpy()
    bin_ = round(LOSSY_FREQUENCY * LOSSY_FFT)
    amplitude = np.abs(np.fft.rfft(series, n=LOSSY_FFT, axis=0)[bin_])
    quality = 1.0 / (4.0 * np.pi * LOSSY_FREQUENCY * (tau - 0.5))
    omega = 2.0 * np.pi * LOSSY_FREQUENCY
    expected = omega * (far - near) / (2.0 * layer.sound_speed * quality)
    assert quality == pytest.approx(63.66, rel=1e-3)
    assert -math.log(amplitude[1] / amplitude[0]) == pytest.approx(expected, rel=2e-3)


def test_a_layer_without_viscosity_is_the_lossless_one_and_a_negative_one_is_refused() -> (
    None
):
    series = lossy_series(
        LayeredHalfSpace(Layer(LOSSY_TOP.sound_speed, 1.0)), [(80, 3)]
    )
    assert (
        relative_error(
            series, lossy_plane_wave([80], Layer(LOSSY_TOP.sound_speed, 1.0))
        )
        < 1e-6
    )
    with pytest.raises(ValueError, match="cannot be negative"):
        Layer(0.5, 1.0, longitudinal_viscosity=-0.1)


def test_a_relaxing_layer_below_one_half_names_tau_without_float_noise() -> None:
    """The refusal reads the ``tau`` the caller gave, rounded, not ``2 c^2 (tau - 1/2)``."""
    with pytest.raises(ValueError, match=r"tau = 0\.45$") as refusal:
        Layer.relaxing(0.5, 1.0, tau=0.45)
    assert "0.0499" not in str(refusal.value)
    assert Layer.relaxing(0.5, 1.0, tau=0.5).longitudinal_viscosity == 0.0
