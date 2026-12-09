# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/config/track_library.py`: the track functions the library ships.

The waveforms are unit shapes of the clock, so each is pinned at the points where its
formula is known in closed form, and by the invariants every periodic shape shares.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import pytest
from hypothesis import given
from neurde.config.components.runtime_control import TrackConfig
from neurde.config.tracks import build_track
from tests.support import strategies as st_k

OMEGA = 0.5
QUARTER = math.pi / 2 / OMEGA
PERIODIC_SHAPES = (
    "sinusoid",
    "sin_cubed",
    "tanh_square",
    "square",
    "triangle",
    "sawtooth",
)
CONTINUOUS_SHAPES = ("sinusoid", "sin_cubed", "tanh_square", "triangle")


def _value(spec: Mapping[str, object], x: float) -> float:
    value = build_track("w", TrackConfig.model_validate(spec)).value(
        t=x, accepted_step=0
    )
    assert isinstance(value, float)
    return value


def test_a_ricker_peaks_at_one_at_its_delay_and_defaults_to_one_and_a_half_periods() -> (
    None
):
    frequency = 0.025
    spec = {"type": "ricker", "frequency": frequency}
    assert _value(spec, 1.5 / frequency) == pytest.approx(1.0)
    shifted = {**spec, "delay": 10.0}
    assert _value(shifted, 10.0) == pytest.approx(1.0)


def test_a_ricker_crosses_zero_where_its_argument_is_one_over_root_two() -> None:
    frequency = 0.025
    crossing = 1.5 / frequency + 1.0 / (math.sqrt(2.0) * math.pi * frequency)
    assert _value(
        {"type": "ricker", "frequency": frequency}, crossing
    ) == pytest.approx(0.0, abs=1e-12)


def test_a_ricker_frequency_is_in_cycles_not_radians() -> None:
    """The wavelet's own convention: a sinusoid's `omega` would put the peak a factor 2
    pi off."""
    frequency = 0.1
    spec = {"type": "ricker", "frequency": frequency}
    assert (
        _value(spec, 1.5 / frequency + 1.0 / frequency)
        < 0.0
        < _value(spec, 1.5 / frequency)
    )


@pytest.mark.parametrize(
    ("shape", "at_quarter", "at_three_quarters"),
    [
        pytest.param("sinusoid", 1.0, -1.0, id="sinusoid"),
        pytest.param("sin_cubed", 1.0, -1.0, id="sin_cubed"),
        pytest.param("square", 1.0, -1.0, id="square"),
        pytest.param("triangle", 1.0, -1.0, id="triangle"),
        pytest.param("tanh_square", math.tanh(3.0), -math.tanh(3.0), id="tanh_square"),
        pytest.param("sawtooth", 0.5, -0.5, id="sawtooth"),
    ],
)
def test_a_periodic_shape_takes_its_known_values_a_quarter_and_three_quarters_through(
    shape: str, at_quarter: float, at_three_quarters: float
) -> None:
    spec = {"type": shape, "omega": OMEGA}
    assert _value(spec, QUARTER) == pytest.approx(at_quarter)
    assert _value(spec, 3 * QUARTER) == pytest.approx(at_three_quarters)


def test_a_sawtooth_drops_by_two_across_the_half_period() -> None:
    spec = {"type": "sawtooth", "omega": OMEGA}
    half_period = math.pi / OMEGA
    assert _value(spec, half_period - 1e-9) == pytest.approx(1.0, abs=1e-6)
    assert _value(spec, half_period + 1e-9) == pytest.approx(-1.0, abs=1e-6)


def test_the_am_shape_is_the_sinusoid_without_modulation_depth() -> None:
    plain = {"type": "sinusoid", "omega": OMEGA}
    flat = {"type": "am", "omega": OMEGA, "depth": 0.0}
    for x in (0.7, 3.1, 11.0):
        assert _value(flat, x) == pytest.approx(_value(plain, x))


def test_the_am_shape_modulates_at_a_quarter_of_omega_by_default() -> None:
    depth = 0.5
    at = 2.3
    default = {"type": "am", "omega": OMEGA, "depth": depth}
    explicit = {**default, "mod_omega": OMEGA / 4.0}
    assert _value(default, at) == pytest.approx(_value(explicit, at))
    assert _value(default, at) == pytest.approx(
        (1.0 + depth * math.cos(OMEGA / 4.0 * at)) * math.sin(OMEGA * at)
    )


def test_a_chirp_advances_the_phase_quadratically() -> None:
    rate = 0.01
    at = 7.0
    spec = {"type": "sinusoid", "omega": OMEGA, "chirp_rate": rate, "phase": 0.3}
    assert _value(spec, at) == pytest.approx(
        math.sin(OMEGA * at + 0.5 * rate * at * at + 0.3)
    )


def test_a_ramp_in_is_zero_at_the_start_half_way_up_mid_ramp_and_one_after() -> None:
    periods = 2.0
    duration = periods * 2.0 * math.pi / OMEGA
    unramped = {"type": "sinusoid", "omega": OMEGA}
    ramped = {**unramped, "ramp_periods": periods}
    assert _value(ramped, 0.0) == 0.0
    mid = duration / 2.0
    assert _value(ramped, mid) == pytest.approx(0.5 * _value(unramped, mid))
    after = duration + 3.0
    assert _value(ramped, after) == pytest.approx(_value(unramped, after))


@pytest.mark.property
@pytest.mark.parametrize("shape", PERIODIC_SHAPES)
@given(
    omega=st_k.finite_floats(0.1, 5.0),
    x=st_k.finite_floats(0.0, 50.0),
    ramp=st_k.finite_floats(0.0, 3.0),
)
def test_a_periodic_shape_stays_within_unit_amplitude(
    shape: str, omega: float, x: float, ramp: float
) -> None:
    value = _value({"type": shape, "omega": omega, "ramp_periods": ramp}, x)
    assert abs(value) <= 1.0 + 1e-12


@pytest.mark.property
@pytest.mark.parametrize("shape", CONTINUOUS_SHAPES)
@given(omega=st_k.finite_floats(0.1, 5.0), x=st_k.finite_floats(0.0, 50.0))
def test_a_continuous_shape_repeats_after_one_period(
    shape: str, omega: float, x: float
) -> None:
    spec = {"type": shape, "omega": omega}
    assert _value(spec, x + 2.0 * math.pi / omega) == pytest.approx(
        _value(spec, x), abs=1e-9
    )


def test_a_drift_holds_its_origin_until_it_starts_then_moves_uniformly() -> None:
    track = build_track(
        "d",
        TrackConfig.model_validate(
            {
                "type": "drift",
                "origin": [20.0, 44.0],
                "velocity": [0.1, -0.2],
                "start": 5.0,
            }
        ),
    )
    assert track.value(t=2.0, accepted_step=0) == (20.0, 44.0)
    assert track.value(t=5.0, accepted_step=0) == (20.0, 44.0)
    assert track.value(t=15.0, accepted_step=0) == pytest.approx((21.0, 42.0))


def test_a_scalar_drift_is_a_steadily_turning_angle() -> None:
    track = build_track(
        "angle",
        TrackConfig.model_validate({"type": "drift", "origin": 0.0, "velocity": 0.175}),
    )
    assert track.value(t=4.0, accepted_step=0) == pytest.approx(0.7)


def test_a_drift_of_mismatched_vectors_is_refused() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        build_track(
            "d",
            TrackConfig.model_validate(
                {"type": "drift", "origin": [0.0, 1.0], "velocity": [1.0, 2.0, 3.0]}
            ),
        )
